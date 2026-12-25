"""
Unified Zero-Leakage Evaluator, Theorem-3 4-Arm PQ Suite, Shared Weighted-ADC PQ16,
and Holm-Bonferroni Statistical Significance Suite for TrajMIQ v2.6 (PVLDB Vol. 20).

Split Discipline:
  - val_vs_trainval : queries [train_end, val_end) vs gallery [0, val_end)
                      (NEVER touches test indices [val_end, N)!)
  - test_vs_all     : queries [val_end, N) vs gallery [0, N)
                      (standard 3,000 x 10,000 protocol)
  - test_vs_test    : queries [val_end, N) vs gallery [val_end, N)
                      (pure inductive 3,000 x 3,000 unseen-vs-unseen protocol)

Section 4.12 Numerical Safety Contract:
  - Explicitly counts `nonfinite_query_count` and `nonfinite_gallery_count`.
  - Non-finite queries receive `0.0` on all retrieval/rank metrics (never silently skipped).
  - Non-finite gallery vectors receive `pred_rank_mat[:, g] = +inf`, `MRR = 0.0` if
    `!isfinite(pred_rank_mat[i, gt_top1])`, and `Spearman = 0.0` if any non-self gallery
    entry is non-finite.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numba as nb
except ImportError:
    class _NumbaFallback:
        prange = staticmethod(range)

        @staticmethod
        def njit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        @staticmethod
        def get_num_threads() -> int:
            return 1

        @staticmethod
        def set_num_threads(n: int) -> None:
            pass

    nb = _NumbaFallback()  # type: ignore[assignment]
import numpy as np
from scipy.stats import rankdata, wilcoxon
import torch

from .head import device_supports_native_bf16
from .preprocess import CompactedTrajectoryStore


@torch.no_grad()
def encode_trips(
    model: torch.nn.Module,
    store: CompactedTrajectoryStore,
    device: torch.device,
    metric: Optional[str] = None,
    batch_size: int = 256,
    indices: Optional[np.ndarray] = None,
    return_unweighted_psi: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Encode trajectories from `CompactedTrajectoryStore` into FP32 unnormalized
    Euclidean embeddings `(M, D)` using length-bucketed batching (eliminating padding
    waste on 10K-1M corpora) and scatter back into exact `indices` order.

    If `return_unweighted_psi=True`, returns the metric-agnostic base concatenation
    `Psi(T) = concat(B_0, ..., B_15)` before `MeasureGateBank` for `TrajMIQ-Shared`
    Weighted-ADC PQ16 indexing.
    """
    raw_m = model.module if hasattr(model, "module") else model
    was_training = raw_m.training
    raw_m.eval()

    n_total = len(store)
    idx_all = np.arange(n_total, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    M = len(idx_all)
    out = np.empty((M, raw_m.embed_dim), dtype=np.float32)
    if M == 0:
        if was_training:
            raw_m.train()
        return out, 0.0

    lens = store.offsets[idx_all + 1] - store.offsets[idx_all]
    order = np.argsort(lens, kind="mergesort")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        ord_sub = order[s:e]
        b_idx = idx_all[ord_sub].tolist()
        b_np = store.collate_indices(b_idx)
        batch = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        if return_unweighted_psi:
            use_bf16_ev = (
                batch["p_tilde"].is_cuda and device_supports_native_bf16(batch["p_tilde"].device)
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_ev):
                bb_out = raw_m.backbone(
                    batch["p_tilde"], batch["ch3"], batch["kin"], batch["scalars"], batch["mask"],
                    je_mask=None, p_iso=batch["p_iso"],
                    bidirectional_parity=getattr(raw_m, "v3_mode", False),
                )
            psi_raw, _ = raw_m.head(
                bb_out, batch["ch3"], batch["scalars"], batch["mask"],
                p_iso=batch["p_iso"], m_trap=batch["m_trap"],
                raw_mbr_iso=batch["raw_mbr_iso"], raw_b14=batch["raw_b14"],
            )
            out[ord_sub] = psi_raw.float().cpu().numpy()
        else:
            emb = raw_m.get_embedding(batch, metric=metric)
            out[ord_sub] = emb.float().cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    if was_training:
        raw_m.train()
    return out, float(elapsed)


def _pairwise_l2_chunk(q_emb: np.ndarray, g_emb: np.ndarray) -> np.ndarray:
    """Exact FP64-accumulated Euclidean distance matrix ||q - g||_2 of shape (Bq, Ng)."""
    q64 = q_emb.astype(np.float64)
    g64 = g_emb.astype(np.float64)
    q_sq = np.sum(q64 * q64, axis=1, keepdims=True)
    g_sq = np.sum(g64 * g64, axis=1, keepdims=True).T
    d2 = np.maximum(q_sq + g_sq - 2.0 * (q64 @ g64.T), 0.0)
    return np.sqrt(d2).astype(np.float32)


def evaluate_protocol(
    embeddings: np.ndarray,
    dist_matrix: np.ndarray,
    query_indices: np.ndarray,
    gallery_indices: np.ndarray,
    sigma_mu: float = 1.0,
    chunk_size: int = 250,
    return_per_query: bool = False,
) -> Dict[str, Any]:
    """
    Exact retrieval + correlation + isometric calibration evaluation for a
    `(query_indices, gallery_indices)` split with strict self-exclusion and
    Section 4.12 non-finite numerical safety contract.
    """
    q_idx = np.asarray(query_indices, dtype=np.int64)
    g_idx = np.asarray(gallery_indices, dtype=np.int64)
    n_q = len(q_idx)
    n_g = len(g_idx)
    assert n_q > 0 and n_g > 1

    max_id = max(int(q_idx.max()), int(g_idx.max())) + 1
    global_to_gpos = np.full(max_id, -1, dtype=np.int64)
    global_to_gpos[g_idx] = np.arange(n_g, dtype=np.int64)

    q_emb_all = np.asarray(embeddings[q_idx], dtype=np.float32)
    g_emb_all = np.asarray(embeddings[g_idx], dtype=np.float32)

    q_finite_mask = np.all(np.isfinite(q_emb_all), axis=1)
    g_finite_mask = np.all(np.isfinite(g_emb_all), axis=1)
    nonfinite_query_count = int(np.sum(~q_finite_mask))
    nonfinite_gallery_count = int(np.sum(~g_finite_mask))

    # Sanitize copies for matrix multiply so one NaN gallery vector never poisons finite columns
    q_safe_all = np.where(q_finite_mask[:, None], q_emb_all, 0.0)
    g_safe_all = np.where(g_finite_mask[:, None], g_emb_all, 0.0)

    hr1 = np.zeros(n_q, dtype=np.float64)
    hr5 = np.zeros(n_q, dtype=np.float64)
    hr10 = np.zeros(n_q, dtype=np.float64)
    hr20 = np.zeros(n_q, dtype=np.float64)
    hr50 = np.zeros(n_q, dtype=np.float64)
    r5_20 = np.zeros(n_q, dtype=np.float64)
    r10_50 = np.zeros(n_q, dtype=np.float64)
    mrr = np.zeros(n_q, dtype=np.float64)
    ndcg10 = np.zeros(n_q, dtype=np.float64)
    spearman_q = np.zeros(n_q, dtype=np.float64)

    sum_pred = 0.0
    sum_gt = 0.0
    sum_pred2 = 0.0
    sum_gt2 = 0.0
    sum_pred_gt = 0.0
    sum_abs_err = 0.0
    sum_sq_err = 0.0
    total_pairs = 0

    discount10 = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        b_q_global = q_idx[start:end]
        Bq = end - start

        pred_raw = _pairwise_l2_chunk(q_safe_all[start:end], g_safe_all)  # (Bq, Ng)
        # Restore +inf on non-finite queries or non-finite gallery columns
        if not np.all(g_finite_mask):
            pred_raw[:, ~g_finite_mask] = np.inf
        for i in range(Bq):
            if not q_finite_mask[start + i]:
                pred_raw[i, :] = np.inf

        gt_chunk = np.asarray(dist_matrix[np.ix_(b_q_global, g_idx)], dtype=np.float32).copy()

        valid_mask = np.ones((Bq, n_g), dtype=bool)
        for i in range(Bq):
            gpos = global_to_gpos[b_q_global[i]]
            if gpos >= 0:
                valid_mask[i, gpos] = False

        pred_cal = pred_raw.astype(np.float64) * float(sigma_mu)
        gt_f64 = gt_chunk.astype(np.float64)
        finite_mask = valid_mask & np.isfinite(gt_f64) & np.isfinite(pred_cal)

        pv = pred_cal[finite_mask]
        gv = gt_f64[finite_mask]
        if pv.size > 0:
            sum_pred += float(np.sum(pv))
            sum_gt += float(np.sum(gv))
            sum_pred2 += float(np.sum(pv * pv))
            sum_gt2 += float(np.sum(gv * gv))
            sum_pred_gt += float(np.sum(pv * gv))
            diff = pv - gv
            sum_abs_err += float(np.sum(np.abs(diff)))
            sum_sq_err += float(np.sum(diff * diff))
            total_pairs += int(pv.size)

        pred_rank_mat = pred_raw.copy()
        gt_rank_mat = gt_chunk.copy()
        for i in range(Bq):
            gpos = global_to_gpos[b_q_global[i]]
            if gpos >= 0:
                pred_rank_mat[i, gpos] = np.inf
                gt_rank_mat[i, gpos] = np.inf

        k50 = min(50, n_g - 1)
        k20 = min(20, n_g - 1)
        k10 = min(10, n_g - 1)
        k5 = min(5, n_g - 1)

        pred_order_50 = np.argpartition(pred_rank_mat, kth=k50, axis=1)[:, :k50]
        gt_order_50 = np.argpartition(gt_rank_mat, kth=k50, axis=1)[:, :k50]

        for i in range(Bq):
            row_idx = start + i
            if not q_finite_mask[row_idx]:
                # Section 4.12: non-finite query gets explicit 0.0 across all metrics
                continue

            p50_raw = pred_order_50[i]
            p50_raw = p50_raw[np.argsort(pred_rank_mat[i, p50_raw])]
            # Retain only finite predicted gallery items
            p50 = [int(x) for x in p50_raw if np.isfinite(pred_rank_mat[i, x])]

            g50 = gt_order_50[i]
            g50 = g50[np.argsort(gt_rank_mat[i, g50])]

            hr1[row_idx] = 1.0 if (len(p50) > 0 and p50[0] == int(g50[0])) else 0.0
            hr5[row_idx] = len(set(p50[:k5]).intersection(set(g50[:k5].tolist()))) / float(k5)
            hr10[row_idx] = len(set(p50[:k10]).intersection(set(g50[:k10].tolist()))) / float(k10)
            hr20[row_idx] = len(set(p50[:k20]).intersection(set(g50[:k20].tolist()))) / float(k20)
            hr50[row_idx] = len(set(p50[:k50]).intersection(set(g50[:k50].tolist()))) / float(k50)
            r5_20[row_idx] = len(set(p50[:k20]).intersection(set(g50[:k5].tolist()))) / float(k5)
            r10_50[row_idx] = len(set(p50[:k50]).intersection(set(g50[:k10].tolist()))) / float(k10)

            gt_top1 = int(g50[0])
            pred_d_top1 = pred_rank_mat[i, gt_top1]
            if not np.isfinite(pred_d_top1):
                mrr[row_idx] = 0.0
            else:
                less = int(np.sum(pred_rank_mat[i] < pred_d_top1))
                eq = int(np.sum(pred_rank_mat[i] == pred_d_top1))
                rank_pos = less + 0.5 * (eq + 1)
                mrr[row_idx] = 1.0 / max(1.0, float(rank_pos))

            gt10_set = set(g50[:k10].tolist())
            p10_pad = p50[:k10]
            if len(p10_pad) > 0:
                rel10 = np.array([1.0 if idx in gt10_set else 0.0 for idx in p10_pad], dtype=np.float64)
                dcg = float(np.sum(rel10 * discount10[:len(rel10)]))
            else:
                dcg = 0.0
            idcg = float(np.sum(discount10[:k10]))
            ndcg10[row_idx] = dcg / max(idcg, 1e-12)

            # Section 4.12: Spearman requires ALL non-self GT-finite gallery predictions to be finite
            expected_valid = valid_mask[i] & np.isfinite(gt_f64[i])
            if np.all(np.isfinite(pred_rank_mat[i, expected_valid])) and np.sum(expected_valid) > 2:
                rx = rankdata(pred_rank_mat[i, expected_valid], method="average")
                ry = rankdata(gt_rank_mat[i, expected_valid], method="average")
                rx -= rx.mean()
                ry -= ry.mean()
                den = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
                spearman_q[row_idx] = float(np.sum(rx * ry) / den) if den > 1e-12 else 0.0
            else:
                spearman_q[row_idx] = 0.0

    if nonfinite_query_count == 0 and nonfinite_gallery_count == 0 and total_pairs > 1:
        mean_p = sum_pred / total_pairs
        mean_g = sum_gt / total_pairs
        var_p = max(sum_pred2 / total_pairs - mean_p * mean_p, 0.0)
        var_g = max(sum_gt2 / total_pairs - mean_g * mean_g, 0.0)
        cov_pg = sum_pred_gt / total_pairs - mean_p * mean_g
        pearson = cov_pg / np.sqrt(var_p * var_g) if (var_p > 1e-15 and var_g > 1e-15) else 0.0
        mae = sum_abs_err / total_pairs
        rmse = np.sqrt(sum_sq_err / total_pairs)
        rel_mae = mae / max(mean_g, 1e-12)
    elif total_pairs > 1:
        # Still report finite-pair error alongside explicit nonfinite counts, Pearson=0 if corrupted
        mean_g = sum_gt / total_pairs
        pearson = 0.0
        mae = sum_abs_err / total_pairs
        rmse = np.sqrt(sum_sq_err / total_pairs)
        rel_mae = mae / max(mean_g, 1e-12)
    else:
        pearson, mae, rmse, rel_mae = float("nan"), float("nan"), float("nan"), float("nan")

    res: Dict[str, Any] = {
        "HR@1": float(np.mean(hr1)),
        "HR@5": float(np.mean(hr5)),
        "HR@10": float(np.mean(hr10)),
        "HR@20": float(np.mean(hr20)),
        "HR@50": float(np.mean(hr50)),
        "R5@20": float(np.mean(r5_20)),
        "R10@50": float(np.mean(r10_50)),
        "MRR": float(np.mean(mrr)),
        "NDCG@10": float(np.mean(ndcg10)),
        "Spearman": float(np.mean(spearman_q)),
        "Pearson": float(pearson),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "RelMAE": float(rel_mae),
        "n_queries": int(n_q),
        "n_gallery": int(n_g),
        "nonfinite_query_count": nonfinite_query_count,
        "nonfinite_gallery_count": nonfinite_gallery_count,
    }
    if return_per_query:
        res["per_query"] = {
            "HR@10": hr10.astype(np.float32),
            "HR@50": hr50.astype(np.float32),
            "R10@50": r10_50.astype(np.float32),
            "MRR": mrr.astype(np.float32),
            "Spearman": spearman_q.astype(np.float32),
        }
    return res


def compute_geometry_diagnostics(
    embeddings: np.ndarray,
    n_blocks: int = 16,
) -> Dict[str, float]:
    """
    Compute Euclidean geometry, isotropy, effective rank, radial norm variance,
    and PQ16 off-block covariance ratio on an embedding matrix Z (M, D).
    """
    z = np.asarray(embeddings, dtype=np.float64)
    finite_rows = np.all(np.isfinite(z), axis=1)
    z = z[finite_rows]
    if len(z) < 2:
        return {
            "norm_mean": 0.0,
            "norm_std": 0.0,
            "norm_cv": 0.0,
            "effective_rank": 0.0,
            "effective_rank_ratio": 0.0,
            "isotropy_participation": 0.0,
            "isotropy_min_max": 0.0,
            "pq_off_block_cov_ratio": 0.0,
        }
    m, d = z.shape
    norms = np.linalg.norm(z, axis=1)
    norm_mean = float(np.mean(norms))
    norm_std = float(np.std(norms))
    norm_cv = norm_std / max(norm_mean, 1e-12)

    zc = z - np.mean(z, axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(1, m - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    eig_sum = float(np.sum(eigvals))

    if eig_sum > 1e-15:
        p = eigvals / eig_sum
        p_pos = p[p > 1e-15]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        eff_rank_ratio = eff_rank / float(d)
        participation_isotropy = float((eig_sum ** 2) / (d * np.sum(eigvals ** 2) + 1e-15))
        cond_isotropy = float(eigvals[0] / max(eigvals[-1], 1e-15))
    else:
        eff_rank, eff_rank_ratio, participation_isotropy, cond_isotropy = 0.0, 0.0, 0.0, 0.0

    cov_norm = float(np.linalg.norm(cov, ord="fro"))
    if d % n_blocks == 0 and cov_norm > 1e-15:
        d_sub = d // n_blocks
        block_diag = np.zeros_like(cov)
        for b in range(n_blocks):
            s, e = b * d_sub, (b + 1) * d_sub
            block_diag[s:e, s:e] = cov[s:e, s:e]
        off_block_ratio = float(np.linalg.norm(cov - block_diag, ord="fro") / cov_norm)
    else:
        off_block_ratio = 0.0

    return {
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "norm_cv": float(norm_cv),
        "effective_rank": eff_rank,
        "effective_rank_ratio": eff_rank_ratio,
        "isotropy_participation": participation_isotropy,
        "isotropy_min_max": cond_isotropy,
        "pq_off_block_cov_ratio": off_block_ratio,
    }


def _make_quiet_pq(faiss_mod: Any, d: int, n_subquantizers: int = 16, nbits: int = 8) -> Any:
    """Create `faiss.IndexPQ` without k-means min_points_per_centroid stderr spam."""
    pq = faiss_mod.IndexPQ(d, n_subquantizers, nbits)
    cp = pq.pq.cp
    cp.min_points_per_centroid = 1
    cp.verbose = False
    pq.pq.cp = cp
    return pq


def _make_quiet_opq(faiss_mod: Any, d: int, n_subquantizers: int = 16, nbits: int = 8) -> Any:
    """Create `faiss.IndexPreTransform(OPQMatrix, IndexPQ)` with quiet clustering params."""
    opq_mat = faiss_mod.OPQMatrix(d, n_subquantizers)
    opq_mat.verbose = False
    opq_mat.niter = 20
    inner_pq = _make_quiet_pq(faiss_mod, d, n_subquantizers, nbits)
    base_pq = _make_quiet_pq(faiss_mod, d, n_subquantizers, nbits)
    try:
        opq_mat.pq = inner_pq.pq
        opq_mat._inner_pq_ref = inner_pq
    except Exception:
        pass
    return faiss_mod.IndexPreTransform(opq_mat, base_pq)


@nb.njit(parallel=True, fastmath=False)
def _weighted_adc_topk_numba(
    codes_db: np.ndarray,   # (N_db, 16) uint8
    luts: np.ndarray,       # (Q, 16, 256) float32
    q_idx: np.ndarray,      # (Q,) int64
    k_top: int,
) -> np.ndarray:
    """Exact Numba single-pass 16-table Weighted-ADC top-k heap scan over `N_db` codes."""
    Q = luts.shape[0]
    n_db = codes_db.shape[0]
    out_ids = np.full((Q, k_top), -1, dtype=np.int64)
    for qi in nb.prange(Q):
        best_d = np.full(k_top, np.inf, dtype=np.float32)
        best_i = np.full(k_top, -1, dtype=np.int64)
        qid = int(q_idx[qi])
        lut = luts[qi]
        tau = np.float32(np.inf)
        for j in range(n_db):
            if j == qid:
                continue
            c = codes_db[j]
            d2 = (
                lut[0, c[0]] + lut[1, c[1]] + lut[2, c[2]] + lut[3, c[3]]
                + lut[4, c[4]] + lut[5, c[5]] + lut[6, c[6]] + lut[7, c[7]]
                + lut[8, c[8]] + lut[9, c[9]] + lut[10, c[10]] + lut[11, c[11]]
                + lut[12, c[12]] + lut[13, c[13]] + lut[14, c[14]] + lut[15, c[15]]
            )
            if d2 < tau:
                pos = k_top - 1
                while pos > 0 and d2 < best_d[pos - 1]:
                    best_d[pos] = best_d[pos - 1]
                    best_i[pos] = best_i[pos - 1]
                    pos -= 1
                best_d[pos] = d2
                best_i[pos] = j
                tau = best_d[k_top - 1]
        for r in range(k_top):
            out_ids[qi, r] = best_i[r]
    return out_ids


def _eval_pq_nn_ids(
    nn_ids: np.ndarray,
    q_idx: np.ndarray,
    dist_matrix: np.ndarray,
    n_total: int,
    prefix: str = "PQ16_",
) -> Dict[str, float]:
    n_q = len(q_idx)
    hr10 = np.zeros(n_q, dtype=np.float64)
    hr50 = np.zeros(n_q, dtype=np.float64)
    r10_50 = np.zeros(n_q, dtype=np.float64)

    k50 = min(50, max(1, n_total - 1))
    k10 = min(10, max(1, n_total - 1))
    for i, g_id in enumerate(q_idx):
        gid_i = int(g_id)
        p_list = [int(x) for x in nn_ids[i] if x >= 0 and int(x) != gid_i][:k50]
        gt_row = np.asarray(dist_matrix[gid_i, :n_total], dtype=np.float32).copy()
        if 0 <= gid_i < n_total:
            gt_row[gid_i] = np.inf
        g50 = np.argpartition(gt_row, kth=k50)[:k50]
        g50 = g50[np.argsort(gt_row[g50])]

        hr10[i] = len(set(p_list[:k10]).intersection(set(g50[:k10].tolist()))) / float(k10)
        hr50[i] = len(set(p_list[:k50]).intersection(set(g50[:k50].tolist()))) / float(k50)
        r10_50[i] = len(set(p_list[:k50]).intersection(set(g50[:k10].tolist()))) / float(k10)

    return {
        f"{prefix}HR@10": float(np.mean(hr10)),
        f"{prefix}HR@50": float(np.mean(hr50)),
        f"{prefix}R10@50": float(np.mean(r10_50)),
    }


def evaluate_pq16_retrieval(
    embeddings: np.ndarray,
    dist_matrix: np.ndarray,
    train_end: int = 6000,
    val_end: int = 7000,
    n_subquantizers: int = 16,
    nbits: int = 8,
) -> Dict[str, float]:
    """
    Fit FAISS IndexPQ(D, M=16, nbits=8) STRICTLY on train=[0, train_end),
    index [0, N), and evaluate test=[val_end, N) top-k retrieval vs exact GT.
    """
    try:
        import faiss
    except ImportError:
        return {}

    n_total, d = embeddings.shape
    if d % n_subquantizers != 0 or train_end < (1 << nbits):
        return {}
    if not np.all(np.isfinite(embeddings)):
        return {"PQ16_HR@10": 0.0, "PQ16_HR@50": 0.0, "PQ16_R10@50": 0.0}

    z_f32 = np.ascontiguousarray(embeddings, dtype=np.float32)
    pq = _make_quiet_pq(faiss, d, n_subquantizers, nbits)
    pq.train(z_f32[:train_end])
    pq.add(z_f32)

    q_idx = np.arange(val_end, n_total, dtype=np.int64)
    k_search = min(55, n_total)
    _, nn_ids = pq.search(z_f32[q_idx], k_search)
    codes_q = pq.sa_encode(z_f32[q_idx])
    recon_q = pq.sa_decode(codes_q)
    recon_mse = float(np.mean(np.sum((z_f32[q_idx] - recon_q) ** 2, axis=1)))
    out = _eval_pq_nn_ids(nn_ids, q_idx, dist_matrix, n_total, prefix="PQ16_")
    out["PQ16_recon_mse"] = recon_mse
    return out


def evaluate_pq16_four_arms(
    embeddings: np.ndarray,
    dist_matrix: np.ndarray,
    train_end: int = 6000,
    val_end: int = 7000,
    n_subquantizers: int = 16,
    nbits: int = 8,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Theorem 3 4-Arm Controlled PQ16 Comparison (all 4 share IDENTICAL exact FlatL2 distances!):
      1. Aligned_PQ16          : Native 16-block TrajMIQ Z
      2. IntraBlock_Ortho_PQ16 : Block-diagonal Haar orthogonal Z @ diag(Q_0, ..., Q_15)
      3. Global_Haar_Ortho_PQ16: Cross-block Haar orthogonal Z @ Q_global
      4. OPQ16                 : Learned OPQ rotation (Ge et al. 2013) trained strictly on [0, train_end)
    """
    try:
        import faiss
    except ImportError:
        return {}

    n_total, d = embeddings.shape
    if d % n_subquantizers != 0 or train_end < (1 << nbits) or not np.all(np.isfinite(embeddings)):
        return {}

    d_sub = d // n_subquantizers
    rng = np.random.default_rng(seed)
    z_f32 = np.ascontiguousarray(embeddings, dtype=np.float32)
    q_idx = np.arange(val_end, n_total, dtype=np.int64)
    k_search = min(55, n_total)

    def _haar_ortho(dim: int) -> np.ndarray:
        q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
        d_sgn = np.sign(np.diag(r))
        d_sgn[d_sgn == 0] = 1.0
        return (q * d_sgn).astype(np.float32)

    q_intra = np.zeros((d, d), dtype=np.float32)
    for b in range(n_subquantizers):
        s, e = b * d_sub, (b + 1) * d_sub
        q_intra[s:e, s:e] = _haar_ortho(d_sub)
    q_global = _haar_ortho(d)

    arms = {
        "Aligned_PQ16": z_f32,
        "IntraBlock_Ortho_PQ16": np.ascontiguousarray(z_f32 @ q_intra, dtype=np.float32),
        "Global_Haar_Ortho_PQ16": np.ascontiguousarray(z_f32 @ q_global, dtype=np.float32),
    }
    results: Dict[str, Any] = {}
    for arm_name, z_arm in arms.items():
        pq = _make_quiet_pq(faiss, d, n_subquantizers, nbits)
        pq.train(z_arm[:train_end])
        pq.add(z_arm)
        _, nn_ids = pq.search(z_arm[q_idx], k_search)
        codes_q = pq.sa_encode(z_arm[q_idx])
        recon_q = pq.sa_decode(codes_q)
        mse = float(np.mean(np.sum((z_arm[q_idx] - recon_q) ** 2, axis=1)))
        m_dict = _eval_pq_nn_ids(nn_ids, q_idx, dist_matrix, n_total, prefix="")
        m_dict["recon_mse"] = mse
        results[arm_name] = m_dict

    # Arm 4: OPQ16 (trained strictly on [0, train_end))
    idx_opq = _make_quiet_opq(faiss, d, n_subquantizers, nbits)
    t_opq0 = time.perf_counter()
    idx_opq.train(z_f32[:train_end])
    opq_train_sec = time.perf_counter() - t_opq0
    idx_opq.add(z_f32)
    _, nn_opq = idx_opq.search(z_f32[q_idx], k_search)
    codes_opq = idx_opq.sa_encode(z_f32[q_idx])
    recon_opq = idx_opq.sa_decode(codes_opq)
    mse_opq = float(np.mean(np.sum((z_f32[q_idx] - recon_opq) ** 2, axis=1)))
    m_opq = _eval_pq_nn_ids(nn_opq, q_idx, dist_matrix, n_total, prefix="")
    m_opq["recon_mse"] = mse_opq
    m_opq["train_sec"] = float(opq_train_sec)
    results["OPQ16"] = m_opq
    return results


def evaluate_shared_weighted_adc_pq16(
    psi_unweighted: np.ndarray,      # (N, D) shared unweighted Psi(T)
    block_weights: np.ndarray,       # (16,) effective per-block gates a_mu * g_{mu, b} * M_{mu, b}
    dist_matrix: Optional[np.ndarray],
    query_indices: np.ndarray,
    train_end: int = 6000,
    db_end: Optional[int] = None,
    gt_top50: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Shared Multi-Metric Weighted-ADC PQ16 (Section 4.6):
    Trains ONE `IndexPQ(D, 16, 8)` (`16 B/traj` total across ALL 4 metrics!) on
    unweighted `Psi(T)[:train_end]`, extracts the `(16, 256, d_sub)` codebook and
    `(N_db, 16)` uint8 codes, and answers queries for ANY metric `mu` using weighted
    ADC lookup tables `LUT_mu[m, c] = w_{mu, m}^2 * ||Psi_m(Q) - C_{m, c}||_2^2`!
    """
    try:
        import faiss
    except ImportError:
        return {}

    n_total, d = psi_unweighted.shape
    n_db = n_total if db_end is None else min(n_total, int(db_end))
    if d % 16 != 0 or train_end < 256 or not np.all(np.isfinite(psi_unweighted[:n_db])):
        return {}
    d_sub = d // 16
    psi_f32 = np.ascontiguousarray(psi_unweighted[:n_db], dtype=np.float32)

    t_b0 = time.perf_counter()
    pq = _make_quiet_pq(faiss, d, 16, 8)
    pq.train(np.ascontiguousarray(psi_unweighted[:train_end], dtype=np.float32))
    codes_db = np.ascontiguousarray(pq.sa_encode(psi_f32), dtype=np.uint8)  # (N_db, 16) uint8 -> 16 B/traj!
    centroids = faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, d_sub)
    build_sec = time.perf_counter() - t_b0

    q_idx = np.asarray(query_indices, dtype=np.int64)
    Q = len(q_idx)
    q_psi = np.ascontiguousarray(psi_unweighted[q_idx], dtype=np.float32).reshape(Q, 16, d_sub)
    w_raw = np.asarray(block_weights, dtype=np.float32)
    if w_raw.ndim == 1 and w_raw.size == 16:
        w_ch = np.broadcast_to(w_raw[:, None], (16, d_sub))
    else:
        w_ch = w_raw.reshape(16, d_sub)
    w2 = (w_ch ** 2)[None, :, None, :]  # (1, 16, 1, d_sub)

    k50 = min(50, max(1, n_db - 1))
    # Warm-up Numba JIT once before timing
    diff_w = centroids[None, :, :, :] - q_psi[:1, :, None, :]
    lut_w = np.ascontiguousarray(np.sum(w2 * (diff_w * diff_w), axis=-1), dtype=np.float32)
    _ = _weighted_adc_topk_numba(codes_db[:min(32, n_db)], lut_w, q_idx[:1], min(k50, max(1, min(32, n_db) - 1)))

    t_s0 = time.perf_counter()
    diff_all = centroids[None, :, :, :] - q_psi[:, :, None, :]  # (Q, 16, 256, d_sub)
    luts = np.ascontiguousarray(np.sum(w2 * (diff_all * diff_all), axis=-1), dtype=np.float32)  # (Q, 16, 256)
    pred_top50 = _weighted_adc_topk_numba(codes_db, luts, q_idx, k50)
    search_ms = (time.perf_counter() - t_s0) * 1000.0 / max(1, Q)

    out: Dict[str, Any] = {
        "bytes_per_traj": 16,
        "index_mb": float(n_db * 16.0 / (1024.0 ** 2)),
        "build_sec": float(build_sec),
        "ms_per_query_py": float(search_ms),
    }

    if gt_top50 is not None:
        hr10 = np.mean([
            len(set(pred_top50[i, :10].tolist()) & set(gt_top50[i, :10].tolist())) / 10.0
            for i in range(Q)
        ])
        hr50 = np.mean([
            len(set(pred_top50[i, :k50].tolist()) & set(gt_top50[i, :k50].tolist())) / float(k50)
            for i in range(Q)
        ])
        r10_50 = np.mean([
            len(set(pred_top50[i, :k50].tolist()) & set(gt_top50[i, :10].tolist())) / 10.0
            for i in range(Q)
        ])
        out.update({"HR@10": float(hr10), "HR@50": float(hr50), "R10@50": float(r10_50)})
    elif dist_matrix is not None:
        m_dict = _eval_pq_nn_ids(pred_top50, q_idx, dist_matrix, n_db, prefix="SharedADC_")
        out.update(m_dict)
    return out


def evaluate_full_split_suite(
    embeddings: np.ndarray,
    dist_matrix: np.ndarray,
    train_end: int = 6000,
    val_end: int = 7000,
    sigma_mu: Optional[float] = None,
    include_pq16: bool = True,
    include_pq_four_arms: bool = False,
    return_per_query_test: bool = False,
) -> Dict[str, Any]:
    """
    Run the complete zero-leakage evaluation suite on embeddings Z (N, D).
    """
    n_total = embeddings.shape[0]
    assert dist_matrix.shape == (n_total, n_total), (
        f"Mismatch: embeddings N={n_total}, dist_matrix={dist_matrix.shape}"
    )

    if sigma_mu is None:
        rng = np.random.default_rng(42)
        ra = rng.integers(0, train_end, size=50000)
        rb = rng.integers(0, train_end, size=50000)
        neq = ra != rb
        vals = np.asarray(dist_matrix[ra[neq], rb[neq]], dtype=np.float64)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        sigma_mu = float(np.median(vals)) if vals.size > 0 else 1.0

    val_q = np.arange(train_end, val_end, dtype=np.int64)
    trainval_g = np.arange(0, val_end, dtype=np.int64)
    test_q = np.arange(val_end, n_total, dtype=np.int64)
    all_g = np.arange(0, n_total, dtype=np.int64)

    val_metrics = evaluate_protocol(
        embeddings, dist_matrix, val_q, trainval_g, sigma_mu=sigma_mu, return_per_query=False
    )
    test_all_metrics = evaluate_protocol(
        embeddings, dist_matrix, test_q, all_g, sigma_mu=sigma_mu, return_per_query=return_per_query_test
    )
    test_only_metrics = evaluate_protocol(
        embeddings, dist_matrix, test_q, test_q, sigma_mu=sigma_mu, return_per_query=False
    )
    geom = compute_geometry_diagnostics(embeddings[val_end:n_total])
    pq_metrics = (
        evaluate_pq16_retrieval(embeddings, dist_matrix, train_end=train_end, val_end=val_end)
        if include_pq16
        else {}
    )

    out: Dict[str, Any] = {
        "sigma_mu": float(sigma_mu),
        "val_vs_trainval": val_metrics,
        "test_vs_all": test_all_metrics,
        "test_vs_test": test_only_metrics,
        "geometry_test": geom,
        "pq16_test_vs_all": pq_metrics,
    }
    if include_pq_four_arms:
        out["pq16_four_arms"] = evaluate_pq16_four_arms(
            embeddings, dist_matrix, train_end=train_end, val_end=val_end
        )
    return out


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """
    Step-down Holm-Bonferroni FWER-adjusted p-values across `M` paired comparisons.
    """
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p_arr)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = float(m - rank_idx)
        val = min(1.0, float(p_arr[orig_idx]) * mult)
        running_max = max(running_max, val)
        adj_sorted[orig_idx] = running_max
    return [float(x) for x in adj_sorted]


def paired_significance_test(
    q_trajmiq: np.ndarray,
    q_baseline: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 2027,
) -> Dict[str, float]:
    """
    Paired statistical significance test across Q=3000 test queries:
      - Mean gain (q_trajmiq - q_baseline)
      - Paired bootstrap 95% confidence interval (B=10,000)
      - Two-sided paired Wilcoxon signed-rank p-value
    """
    a = np.asarray(q_trajmiq, dtype=np.float64)
    b = np.asarray(q_baseline, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    diff = a - b
    n = len(diff)
    mean_diff = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(diff[boot_idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) >= 10:
        _, p_val = wilcoxon(nonzero, alternative="two-sided")
    else:
        p_val = 1.0

    return {
        "mean_trajmiq": float(np.mean(a)),
        "mean_baseline": float(np.mean(b)),
        "mean_gain": mean_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wilcoxon_p": float(p_val),
        "n_queries": int(n),
    }
