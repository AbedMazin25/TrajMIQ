"""
Stage-2 Variance-Preserving Co-Mined Active Candidate Ranking (VP-CACR) for TrajMIQ v2.6.

Key Guarantees (Section 4.5 & 4.6, PVLDB Vol. 20):
  1. Canonical `METRIC_NAME_TO_ID` imported from `trajmiq.constants` matching
     `scripts._distance_kernels:metric2d_dispatch` (`0=hausdorff, 1=dtw, 2=frechet, 3=erp`).
  2. Static `sigma_mu` estimated ONCE before Stage 2 on 50,000 fixed-seed random
     training pairs in `[train_lo, train_hi)` (zero target-scale drift).
  3. Sub-quadratic multi-source candidate miner with `(traj_id, is_reversed)` integer
     keys `key = 2 * global_id + int(is_rev)` and `SparsePairDistanceOracle` backed by
     `compute_indexed_pairs_rev` on original UNCOMPACTED trajectories.
     - Directed metrics (`dtw`, `frechet`, `erp`) include explicit `T_a^rev` self-reversal
       negatives + corridor hard negatives.
     - `hausdorff` disables `T^rev` negatives (`rev == 0` strictly).
  4. Size-balanced 2D Hilbert spatial anchor bucketing (`B_a = 32` anchors/step) to
     maximize candidate sharing per mini-batch.
  5. Strict `< 2.5 GB` peak VRAM & zero live/overflow bias:
     - `dropout = 0.0` on BOTH `U_overflow` and `U_grad`.
     - `U_overflow` runs BEFORE the live forward on unwrapped `raw_model` under
       `torch.no_grad()` in micro-batches of `<= 192`.
     - Live `ddp_model` runs EXACTLY ONCE per step on `U_grad <= 192` keys.
  6. Supports both `train_stage2` (`TrajMIQ-PerMetric`) and `train_stage2_shared`
     (`TrajMIQ-Shared` single-forward 4-metric joint training).
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    from trajmiq.experiments._distance_kernels import compute_indexed_pairs_rev, compute_query_to_db
except ImportError:
    from trajmiq.experiments._distance_kernels import compute_indexed_pairs_rev, compute_query_to_db

from .constants import METRIC_NAMES, METRIC_NAME_TO_ID, NUM_HEAD_BLOCKS, STRUCTURAL_BLOCK_MASKS_V3
from .exact_bnb import PackedSTRTreeIndex
from .head import TrajMIQHybridOptimizer, TrajMIQModel
from .preprocess import CompactedTrajectoryStore, RawTrajectoryCorpus, compute_coord_transport_128
from .stage1 import cluster_supports_fast_amp, cluster_supports_native_bf16

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:
    faiss = None
    _HAS_FAISS = False


# ---------------------------------------------------------------------------
# 2D Hilbert Curve Spatial Bucketing (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _hilbert_xy_to_d_vec(ix: np.ndarray, iy: np.ndarray, order_bits: int = 12) -> np.ndarray:
    """Vectorized 2D `(ix, iy)` in `[0, 2^order_bits)` -> 1D Hilbert index."""
    x = ix.astype(np.int64).copy()
    y = iy.astype(np.int64).copy()
    d = np.zeros_like(x, dtype=np.int64)
    s = 1 << (order_bits - 1)
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += (s * s) * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))
        rot_mask = ~ry
        flip_mask = rot_mask & rx
        nx = np.where(flip_mask, (1 << order_bits) - 1 - x, x)
        ny = np.where(flip_mask, (1 << order_bits) - 1 - y, y)
        x = np.where(rot_mask, ny, x)
        y = np.where(rot_mask, nx, y)
        s >>= 1
    return d


def build_hilbert_anchor_order(
    store: CompactedTrajectoryStore,
    anchor_global_ids: np.ndarray,
    bucket_size: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Order `0 .. len(anchor_global_ids)-1` along a 2D Hilbert space-filling curve over
    trajectory centroids `scalars[:, 7:9]`, then shuffle the size-`bucket_size` spatial
    buckets so each mini-batch of `4` buckets (`32` anchors) exhibits high candidate overlap.
    """
    A = len(anchor_global_ids)
    if A <= bucket_size:
        return rng.permutation(A) if rng is not None else np.arange(A, dtype=np.int64)

    centers = store.scalars[anchor_global_ids, 7:9].astype(np.float64)
    lo = np.percentile(centers, 1.0, axis=0)
    hi = np.percentile(centers, 99.0, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    u = np.clip((centers - lo) / span, 0.0, 0.999999)
    grid = 1 << 12
    ix = (u[:, 0] * grid).astype(np.int64)
    iy = (u[:, 1] * grid).astype(np.int64)
    h_keys = _hilbert_xy_to_d_vec(ix, iy, order_bits=12)
    hilbert_ord = np.argsort(h_keys, kind="mergesort")

    if rng is None:
        return hilbert_ord

    n_full = A // bucket_size
    if n_full <= 1:
        return hilbert_ord
    buckets = hilbert_ord[:n_full * bucket_size].reshape(n_full, bucket_size).copy()
    # Jitter order within each spatial bucket and permute bucket order
    for b_i in range(n_full):
        buckets[b_i] = buckets[b_i, rng.permutation(bucket_size)]
    b_perm = rng.permutation(n_full)
    ordered = buckets[b_perm].reshape(-1)
    if n_full * bucket_size < A:
        tail = hilbert_ord[n_full * bucket_size:]
        ordered = np.concatenate([ordered, tail], axis=0)
    return ordered


# ---------------------------------------------------------------------------
# FAISS / Fallback Exact L2 Search Helper
# ---------------------------------------------------------------------------

def _knn_search_l2(
    db_vecs: np.ndarray,
    query_vecs: np.ndarray,
    k: int,
    use_hnsw: bool = True,
) -> np.ndarray:
    n_db, dim = db_vecs.shape
    k_eff = min(int(k), n_db)
    db_c = np.ascontiguousarray(db_vecs, dtype=np.float32)
    q_c = np.ascontiguousarray(query_vecs, dtype=np.float32)

    if _HAS_FAISS:
        if use_hnsw and n_db >= 2048:
            index = faiss.IndexHNSWFlat(dim, 32)
            index.hnsw.efConstruction = 128
            index.hnsw.efSearch = max(128, k_eff * 2)
            index.add(db_c)
        else:
            index = faiss.IndexFlatL2(dim)
            index.add(db_c)
        _, idx = index.search(q_c, k_eff)
        bad = idx < 0
        if np.any(bad):
            idx[bad] = 0
        return idx.astype(np.int64)

    db_t = torch.from_numpy(db_c)
    out = np.empty((len(q_c), k_eff), dtype=np.int64)
    for s in range(0, len(q_c), 256):
        e = min(s + 256, len(q_c))
        d = torch.cdist(torch.from_numpy(q_c[s:e]), db_t, p=2.0)
        out[s:e] = torch.topk(d, k=k_eff, dim=1, largest=False).indices.numpy()
    return out


# ---------------------------------------------------------------------------
# Sparse Exact Numba Distance Oracle Supporting `(i, j, rev_j)`
# ---------------------------------------------------------------------------

class SparsePairDistanceOracle:
    """
    Computes exact trajectory distances strictly on requested sparse pairs via
    parallel Numba kernels on ORIGINAL UNCOMPACTED trajectories (`corpus`) and
    caches `(i, j, rev_j) -> float32` (`(min_id, max_id, 0)` when `rev_j == False`).
    Never allocates an `N_train x N_train` matrix!
    """

    def __init__(
        self,
        corpus: RawTrajectoryCorpus,
        metric: str,
        erp_gap_lon: float,
        erp_gap_lat: float,
    ):
        self.metric = metric.lower()
        assert self.metric in METRIC_NAME_TO_ID, f"Unknown metric {metric}"
        self.metric_id = METRIC_NAME_TO_ID[self.metric]
        self.gx = float(erp_gap_lon)
        self.gy = float(erp_gap_lat)
        self.flat_xy, self.offsets = corpus.slice_xy_packed(None)
        self.cache: Dict[Tuple[int, int, int], float] = {}
        self.oracle_calls: int = 0

    def query_pairs_keyed(
        self,
        anchor_gids: np.ndarray,  # (M,) int64 global IDs (always unreversed)
        cand_keys: np.ndarray,    # (M,) int64 encoded `2 * cand_gid + rev_j`
    ) -> np.ndarray:
        M = len(anchor_gids)
        out = np.zeros(M, dtype=np.float32)
        miss_i: List[int] = []
        miss_j: List[int] = []
        miss_r: List[int] = []
        miss_keys: List[Tuple[int, int, int]] = []
        missing_set = set()

        for row_idx in range(M):
            i = int(anchor_gids[row_idx])
            ck = int(cand_keys[row_idx])
            j = ck >> 1
            r = ck & 1
            if self.metric == "hausdorff":
                r = 0
            if i == j and r == 0:
                continue
            key = (min(i, j), max(i, j), 0) if r == 0 else (i, j, 1)
            if key not in self.cache and key not in missing_set:
                missing_set.add(key)
                miss_keys.append(key)
                miss_i.append(key[0])
                miss_j.append(key[1])
                miss_r.append(key[2])

        if miss_keys:
            pi = np.asarray(miss_i, dtype=np.int64)
            pj = np.asarray(miss_j, dtype=np.int64)
            pr = np.asarray(miss_r, dtype=np.uint8)
            vals = compute_indexed_pairs_rev(
                self.flat_xy, self.offsets, pi, pj, pr, self.metric_id, self.gx, self.gy
            )
            self.oracle_calls += len(miss_keys)
            for idx_k, key in enumerate(miss_keys):
                self.cache[key] = float(vals[idx_k])

        for row_idx in range(M):
            i = int(anchor_gids[row_idx])
            ck = int(cand_keys[row_idx])
            j = ck >> 1
            r = 0 if self.metric == "hausdorff" else (ck & 1)
            if i == j and r == 0:
                out[row_idx] = 0.0
            else:
                key = (min(i, j), max(i, j), 0) if r == 0 else (i, j, 1)
                out[row_idx] = self.cache[key]
        return out

    def query_pairs(self, pairs_ij: np.ndarray) -> np.ndarray:
        """Backward-compatible `(M, 2)` unreversed pair query."""
        anc = np.asarray(pairs_ij[:, 0], dtype=np.int64)
        c_keys = np.asarray(pairs_ij[:, 1], dtype=np.int64) * 2
        return self.query_pairs_keyed(anc, c_keys)


def estimate_static_sigma_mu(
    oracle: SparsePairDistanceOracle,
    train_ids: np.ndarray,
    n_pairs: int = 50000,
    seed: int = 42,
) -> float:
    """
    Compute static `sigma_mu` ONCE before Stage 2 on `n_pairs` fixed-seed random
    off-diagonal training pairs in `train_ids` (zero target drift across epochs).
    """
    N = len(train_ids)
    if N < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, N, size=n_pairs)
    ib = rng.integers(0, N - 1, size=n_pairs)
    ib = np.where(ib >= ia, ib + 1, ib)
    anc = train_ids[ia]
    c_keys = train_ids[ib] * 2
    vals = oracle.query_pairs_keyed(anc, c_keys)
    pos = vals[np.isfinite(vals) & (vals > 1e-8)]
    return float(max(np.median(pos), 1e-6)) if pos.size > 0 else 1.0


# ---------------------------------------------------------------------------
# Landmarks & Batched Encoding Helpers
# ---------------------------------------------------------------------------

def select_kuratowski_landmarks(
    train_embs: np.ndarray,
    n_landmarks: int = 8,
    seed: int = 2021,
) -> np.ndarray:
    N = len(train_embs)
    K = min(n_landmarks, N)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(0, N))]
    min_d2 = np.sum((train_embs - train_embs[chosen[0]]) ** 2, axis=1)
    for _ in range(1, K):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((train_embs - train_embs[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return np.asarray(chosen, dtype=np.int64)


@torch.no_grad()
def encode_corpus_subset(
    model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    global_ids: np.ndarray,
    device: torch.device,
    metric: Optional[str] = None,
    reverse: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    gids_arr = np.asarray(global_ids, dtype=np.int64)
    N = len(gids_arr)
    out = np.empty((N, model.embed_dim), dtype=np.float32)
    if N == 0:
        if was_training:
            model.train()
        return out
    lens = store.offsets[gids_arr + 1] - store.offsets[gids_arr]
    order = np.argsort(lens, kind="mergesort")
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        ord_sub = order[s:e]
        b_np = store.collate_indices(gids_arr[ord_sub].tolist(), reverse=reverse)
        b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        emb = model.get_embedding(b, metric=metric)
        out[ord_sub] = emb.float().cpu().numpy()
    if was_training:
        model.train()
    return out


@torch.no_grad()
def encode_keyed_subset(
    model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    keys: np.ndarray,  # (U,) int64 where gid = keys >> 1, rev = bool(keys & 1)
    device: torch.device,
    metric: Optional[str] = None,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    micro_batch: int = 256,
) -> torch.Tensor:
    """
    Deterministic length-bucketed `torch.no_grad()` encoder for `(gid, rev)` keys on
    unwrapped `raw_model`. Sorting by trajectory length eliminates `max_len` padding
    waste (~6x-10x faster, ~6x lower VRAM) and scatters back into exact `keys` order.
    """
    U = len(keys)
    out = torch.empty((U, model.embed_dim), dtype=torch.float32, device=device)
    if U == 0:
        return out
    gids_all = keys >> 1
    lens = store.offsets[gids_all + 1] - store.offsets[gids_all]
    order = np.argsort(lens, kind="mergesort")
    for s in range(0, U, micro_batch):
        e = min(s + micro_batch, U)
        ord_sub = order[s:e]
        sub_k = keys[ord_sub]
        gids = (sub_k >> 1).tolist()
        revs = ((sub_k & 1) != 0).tolist()
        b_np = store.collate_indices(gids, reverse=revs)
        b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            bb_out = model.backbone(
                b["p_tilde"], b["ch3"], b["kin"], b["scalars"], b["mask"],
                je_mask=None, p_iso=b["p_iso"],
                bidirectional_parity=bool(getattr(model, "v3_mode", False)),
            )
        with torch.amp.autocast("cuda", enabled=False):
            _, blocks = model.head(
                bb_out, b["ch3"], b["scalars"], b["mask"],
                p_iso=b["p_iso"], m_trap=b["m_trap"],
                raw_mbr_iso=b["raw_mbr_iso"], raw_b14=b["raw_b14"],
            )
            eff_m = None if model.disable_measure_gates else metric
            emb = model.gates.apply(blocks, metric=eff_m)
            if model.head.posthoc_dense is not None:
                emb = model.head.posthoc_dense(emb.float())
            if model.sphere_l2_ablation:
                ef = emb.float()
                emb = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        ord_t = torch.from_numpy(ord_sub).to(device=device, dtype=torch.long)
        out[ord_t] = emb.detach().float()
    return out


@torch.no_grad()
def encode_keyed_unweighted_psi(
    model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    keys: np.ndarray,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    micro_batch: int = 256,
) -> torch.Tensor:
    """
    Length-sorted `torch.no_grad()` unweighted `Psi(T)` bank encoder for `is_v3`:
    computes detached unweighted `(U, D)` FP32 representations so `MeasureGateBank`
    always runs live with zero gate staleness across both `live_k` and `over_k`.
    """
    U = len(keys)
    out = torch.empty((U, model.embed_dim), dtype=torch.float32, device=device)
    if U == 0:
        return out
    gids_all = keys >> 1
    lens = store.offsets[gids_all + 1] - store.offsets[gids_all]
    order = np.argsort(lens, kind="mergesort")
    for s in range(0, U, micro_batch):
        e = min(s + micro_batch, U)
        ord_sub = order[s:e]
        sub_k = keys[ord_sub]
        gids = (sub_k >> 1).tolist()
        revs = ((sub_k & 1) != 0).tolist()
        b_np = store.collate_indices(gids, reverse=revs)
        b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            bb_out = model.backbone(
                b["p_tilde"], b["ch3"], b["kin"], b["scalars"], b["mask"],
                je_mask=None, p_iso=b["p_iso"],
                bidirectional_parity=bool(getattr(model, "v3_mode", False)),
            )
        with torch.amp.autocast("cuda", enabled=False):
            psi, _ = model.head(
                bb_out, b["ch3"], b["scalars"], b["mask"],
                p_iso=b["p_iso"], m_trap=b["m_trap"],
                raw_mbr_iso=b["raw_mbr_iso"], raw_b14=b["raw_b14"],
            )
        ord_t = torch.from_numpy(ord_sub).to(device=device, dtype=torch.long)
        out[ord_t] = psi.detach().float()
    return out


@torch.no_grad()
def encode_keyed_shared_subset(
    model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    keys: np.ndarray,
    device: torch.device,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    micro_batch: int = 256,
    metrics: Sequence[str] = METRIC_NAMES,
) -> Dict[str, torch.Tensor]:
    """Encode `backbone` + `head` once per trajectory for the requested gated banks."""
    U = len(keys)
    out_by_m = {
        m: torch.empty((U, model.embed_dim), dtype=torch.float32, device=device)
        for m in metrics
    }
    if U == 0:
        return out_by_m
    gids_all = keys >> 1
    lens = store.offsets[gids_all + 1] - store.offsets[gids_all]
    order = np.argsort(lens, kind="mergesort")
    for s in range(0, U, micro_batch):
        e = min(s + micro_batch, U)
        ord_sub = order[s:e]
        sub_k = keys[ord_sub]
        gids = (sub_k >> 1).tolist()
        revs = ((sub_k & 1) != 0).tolist()
        b_np = store.collate_indices(gids, reverse=revs)
        b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            bb_out = model.backbone(
                b["p_tilde"], b["ch3"], b["kin"], b["scalars"], b["mask"],
                je_mask=None, p_iso=b["p_iso"],
                bidirectional_parity=bool(getattr(model, "v3_mode", False)),
            )
        with torch.amp.autocast("cuda", enabled=False):
            _, blocks = model.head(
                bb_out, b["ch3"], b["scalars"], b["mask"],
                p_iso=b["p_iso"], m_trap=b["m_trap"],
                raw_mbr_iso=b["raw_mbr_iso"], raw_b14=b["raw_b14"],
            )
            ord_t = torch.from_numpy(ord_sub).to(device=device, dtype=torch.long)
            for mu in metrics:
                emb_mu = model.gates.apply(blocks, metric=None if model.disable_measure_gates else mu)
                if model.head.posthoc_dense is not None:
                    emb_mu = model.head.posthoc_dense(emb_mu.float())
                if model.sphere_l2_ablation:
                    ef = emb_mu.float()
                    emb_mu = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                out_by_m[mu][ord_t] = emb_mu.detach().float()
    return out_by_m


# ---------------------------------------------------------------------------
# Sub-Quadratic Multi-Source VP-CACR Candidate Miner
# ---------------------------------------------------------------------------

def _precompute_exact_train_positives(
    corpus: RawTrajectoryCorpus,
    oracle: SparsePairDistanceOracle,
    train_ids: np.ndarray,
    metric: str,
    k_top: int = 32,
    ct_train_vecs: Optional[np.ndarray] = None,
    s1_train_vecs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extract 100% exact top-`k_top` forward GT neighbors strictly inside `train_ids`
    (`0` val/test leakage) via warm-started `PackedSTRTreeIndex`, pre-populating
    `oracle.cache` and accounting all exact DP evaluations in `oracle.oracle_calls`.
    Returns `(N_train, k_eff_bnb)` int64 local indices in `[0, N_train)`.
    """
    N_train = len(train_ids)
    k_bnb = min(int(k_top), max(1, N_train - 1))
    flat_xy_tr, offsets_tr = corpus.slice_xy_packed(train_ids)
    bnb_idx = PackedSTRTreeIndex(
        flat_xy=flat_xy_tr,
        offsets=offsets_tr,
        n_db=N_train,
        metric=metric,
        gx=oracle.gx,
        gy=oracle.gy,
        train_end=N_train,
        fanout=16,
    )
    oracle.oracle_calls += int(bnb_idx.init_oracle_calls)

    warm_parts: List[np.ndarray] = []
    k_warm = min(max(k_bnb + 8, 36), N_train)
    if ct_train_vecs is not None:
        warm_parts.append(_knn_search_l2(ct_train_vecs, ct_train_vecs, k=k_warm, use_hnsw=(N_train >= 8192)))
    if s1_train_vecs is not None:
        warm_parts.append(_knn_search_l2(s1_train_vecs, s1_train_vecs, k=k_warm, use_hnsw=(N_train >= 8192)))
    init_cands = np.concatenate(warm_parts, axis=1).astype(np.int64) if warm_parts else None

    all_local_q = np.arange(N_train, dtype=np.int64)
    top_local, top_dists, dp_calls = bnb_idx.query_batch_exact(
        all_local_q, k_top=k_bnb, init_cands_batch=init_cands, n_threads=16
    )
    oracle.oracle_calls += int(dp_calls)

    for loc_i in range(N_train):
        gid_i = int(train_ids[loc_i])
        for rank_j in range(k_bnb):
            loc_j = int(top_local[loc_i, rank_j])
            if 0 <= loc_j < N_train and loc_j != loc_i:
                gid_j = int(train_ids[loc_j])
                d_val = float(top_dists[loc_i, rank_j])
                if np.isfinite(d_val):
                    key = (min(gid_i, gid_j), max(gid_i, gid_j), 0)
                    oracle.cache[key] = d_val
    return top_local


def mine_subquadratic_candidates(
    raw_model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    oracle: SparsePairDistanceOracle,
    train_ids: np.ndarray,
    active_local_idx: np.ndarray,
    ct_train_vecs: Optional[np.ndarray],
    metric: str,
    device: torch.device,
    k_total: int = 64,
    use_coord_cominer: bool = True,
    seed: int = 2021,
    s1_train_vecs: Optional[np.ndarray] = None,
    exact_top_local: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mine `k_total` diverse candidate keys `2 * global_id + rev` per active anchor:
      - Source 0 (v3): Exact GT top-K positives on `train_ids` via `PackedSTRTreeIndex`
      - Source 1: Live Stage-2 kNN (captures live false-positive impostors!)
      - Source 2: Frozen 128-D Analytical Coord-Transport kNN (+ Frozen Stage-1 JEPA kNN in v3)
      - Source 3: Semi-hard shell + Explicit `T_a^rev` & reversed corridor
                  negatives for directed metrics (`dtw`, `frechet`, `erp`)
      - Source 4: Kuratowski landmarks (8) + stratified global negatives
    Returns:
      cand_keys_sorted  : (A, k_eff) int64 (`2 * gid + rev`)
      cand_dists_sorted : (A, k_eff) float32 exact GT distances sorted ascending
    """
    metric = metric.lower()
    is_directed = metric != "hausdorff"
    N_train = len(train_ids)
    A = len(active_local_idx)
    k_eff = min(k_total, max(1, (2 * N_train - 1) if is_directed else (N_train - 1)))
    rng = np.random.default_rng(seed)

    live_train_embs = encode_corpus_subset(
        raw_model, store, train_ids, device=device, metric=metric, reverse=False
    )
    anchor_embs = live_train_embs[active_local_idx]
    anchor_global_ids = train_ids[active_local_idx]

    shell_top = min(256, N_train)
    live_knn = _knn_search_l2(live_train_embs, anchor_embs, k=shell_top, use_hnsw=True)

    q_exact = (
        min(int(exact_top_local.shape[1]), max(4, (k_eff * 3) // 10))
        if exact_top_local is not None
        else 0
    )
    q_live = max(16, min(40, k_eff // 3)) if s1_train_vecs is not None else 16
    q_s1 = max(6, min(20, k_eff // 5)) if s1_train_vecs is not None else 0
    q_ct = max(6, min(20, k_eff // 5)) if s1_train_vecs is not None else 16
    q_sh = max(6, min(16, k_eff // 8)) if s1_train_vecs is not None else 8

    if use_coord_cominer and ct_train_vecs is not None:
        ct_knn = _knn_search_l2(
            ct_train_vecs,
            ct_train_vecs[active_local_idx],
            k=min(max(20, q_ct + 4), N_train),
            use_hnsw=(N_train >= 8192),
        )
    else:
        ct_knn = None

    if s1_train_vecs is not None:
        if raw_model.disable_measure_gates:
            s1_m = np.ascontiguousarray(s1_train_vecs, dtype=np.float32)
        else:
            ch_m_np = raw_model.gates.get_channel_mask(metric).detach().cpu().numpy().reshape(1, -1).astype(np.float32)
            s1_m = np.ascontiguousarray(s1_train_vecs * ch_m_np, dtype=np.float32)
        s1_knn = _knn_search_l2(
            s1_m,
            s1_m[active_local_idx],
            k=min(max(24, q_s1 + 4), N_train),
            use_hnsw=(N_train >= 8192),
        )
    else:
        s1_knn = None

    if is_directed:
        rev_anchor_embs = encode_corpus_subset(
            raw_model, store, anchor_global_ids, device=device, metric=metric, reverse=True
        )
        rev_knn = _knn_search_l2(live_train_embs, rev_anchor_embs, k=min(12, N_train), use_hnsw=True)
    else:
        rev_knn = None

    landmarks_local = select_kuratowski_landmarks(live_train_embs, n_landmarks=min(8, N_train), seed=seed)

    cand_keys = np.empty((A, k_eff), dtype=np.int64)
    for a_i in range(A):
        self_gid = int(anchor_global_ids[a_i])
        self_key = 2 * self_gid
        picked: List[int] = []
        seen = {self_key}

        def _add_local(seq, limit: int, rev_flag: int = 0):
            cnt = 0
            for x in seq:
                xi = int(x)
                if 0 <= xi < N_train:
                    gid = int(train_ids[xi])
                    key = 2 * gid + (rev_flag if is_directed else 0)
                    if key not in seen:
                        seen.add(key)
                        picked.append(key)
                        cnt += 1
                        if cnt >= limit or len(picked) >= k_eff:
                            break

        # Source 0 (v3): Exact top-K GT positives strictly inside train_ids
        if exact_top_local is not None and q_exact > 0:
            _add_local(exact_top_local[a_i], q_exact, rev_flag=0)
        # Source 1: Live kNN (skips already-seen true positives -> captures pure live impostors!)
        _add_local(live_knn[a_i], q_live, rev_flag=0)
        # Source 1b (v3): Frozen Stage-1 JEPA kNN
        if s1_knn is not None and q_s1 > 0:
            _add_local(s1_knn[a_i], q_s1, rev_flag=0)
        # Source 2: Analytical Coord-Transport kNN
        if ct_knn is not None:
            _add_local(ct_knn[a_i], q_ct, rev_flag=0)
        # Source 3b: Explicit self-reversal T_a^rev + reversed corridor neighbors (directed only!)
        # Placed ahead of semi-hard shell fill so k_eff never truncates orientation negatives.
        if is_directed:
            self_rev_key = 2 * self_gid + 1
            if self_rev_key not in seen and len(picked) < k_eff:
                seen.add(self_rev_key)
                picked.append(self_rev_key)
            if rev_knn is not None:
                _add_local(rev_knn[a_i], 4, rev_flag=0)
                _add_local(live_knn[a_i, :6], 3, rev_flag=1)
        # Source 4a: Kuratowski landmarks (8) + guaranteed global calibration negatives (6)
        _add_local(landmarks_local, 8, rev_flag=0)
        g_added = 0
        g_attempts = 0
        while g_added < 6 and len(picked) < k_eff and g_attempts < 36:
            g_attempts += 1
            r_loc = int(rng.integers(0, N_train))
            key = 2 * int(train_ids[r_loc])
            if key not in seen:
                seen.add(key)
                picked.append(key)
                g_added += 1
        # Source 3a: Semi-hard shell [q_live + 1 .. shell_top] fills remaining candidate budget
        sh_start = min(q_live + 1, shell_top)
        if shell_top > sh_start and len(picked) < k_eff:
            shell_slice = live_knn[a_i, sh_start:shell_top]
            perm_sh = shell_slice[rng.permutation(len(shell_slice))]
            _add_local(perm_sh, q_sh, rev_flag=0)
        # Source 4b: Stratified global negatives to fill any remaining slots up to k_eff
        attempts = 0
        while len(picked) < k_eff and attempts < k_eff * 6:
            attempts += 1
            r_loc = int(rng.integers(0, N_train))
            key = 2 * int(train_ids[r_loc])
            if key not in seen:
                seen.add(key)
                picked.append(key)
        if len(picked) < k_eff:
            for rev_fb in ((0, 1) if is_directed else (0,)):
                for r_loc in range(N_train):
                    key = 2 * int(train_ids[r_loc]) + rev_fb
                    if key not in seen:
                        seen.add(key)
                        picked.append(key)
                        if len(picked) >= k_eff:
                            break
                if len(picked) >= k_eff:
                    break
        cand_keys[a_i] = np.asarray(picked[:k_eff], dtype=np.int64)

    anchor_col = np.repeat(anchor_global_ids, k_eff)
    flat_dists = oracle.query_pairs_keyed(anchor_col, cand_keys.reshape(-1)).reshape(A, k_eff)

    sort_order = np.argsort(flat_dists, axis=1)
    cand_keys_sorted = np.take_along_axis(cand_keys, sort_order, axis=1)
    cand_dists_sorted = np.take_along_axis(flat_dists, sort_order, axis=1)
    return cand_keys_sorted, cand_dists_sorted


def mine_dense_oracle_ablation(
    full_train_dis: np.ndarray,
    train_ids: np.ndarray,
    k_total: int = 64,
    seed: int = 2021,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Arm B (Exact O(N^2) Train Matrix control arm for 10K scalability validation)."""
    N_train = len(train_ids)
    k_eff = min(k_total, N_train - 1)
    rng = np.random.default_rng(seed)
    cand_keys = np.empty((N_train, k_eff), dtype=np.int64)
    cand_dists = np.empty((N_train, k_eff), dtype=np.float32)

    pos_vals = full_train_dis[np.triu_indices(N_train, k=1)]
    sigma_mu = float(max(np.median(pos_vals[pos_vals > 1e-8]), 1e-6))

    for i in range(N_train):
        row = full_train_dis[i].copy()
        row[i] = np.inf
        order = np.argsort(row)
        top24 = order[:min(24, k_eff)]
        rem_need = k_eff - len(top24)
        shell = order[24:min(256, N_train - 1)]
        sh_pick = shell[rng.permutation(len(shell))[:min(20, rem_need)]]
        rem_need -= len(sh_pick)
        far_pool = order[min(256, N_train - 1):N_train - 1]
        if len(far_pool) >= rem_need and rem_need > 0:
            far_pick = far_pool[rng.choice(len(far_pool), size=rem_need, replace=False)]
        else:
            far_pick = order[len(top24) + len(sh_pick):k_eff]
        sel = np.concatenate([top24, sh_pick, far_pick])[:k_eff]
        d_sel = full_train_dis[i, sel]
        so = np.argsort(d_sel)
        cand_keys[i] = 2 * train_ids[sel[so]]
        cand_dists[i] = d_sel[so]
    return cand_keys, cand_dists, sigma_mu


# ---------------------------------------------------------------------------
# Prioritized `U_grad` vs `U_overflow` Partitioning (`< 2.5 GB` Peak VRAM!)
# ---------------------------------------------------------------------------

def partition_live_and_overflow_keys(
    anc_keys: np.ndarray,   # (B_a,) int64 `2 * anc_gid`
    cnd_keys: np.ndarray,   # (B_a, K) int64 `2 * cnd_gid + rev` (sorted ascending by GT dist)
    u_grad_cap: int = 192,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministically partition all unique `(gid, rev)` keys in a mini-batch into:
      - `live_keys`     (`<= u_grad_cap`): ALL anchors + highest-priority top positives
                        and semi-hard candidates across anchors (column-major priority!).
      - `overflow_keys` (`U_overflow`): remaining tail candidates evaluated BEFORE the
                        live forward pass under `torch.no_grad()`.
      - `inv_idx`       (`B_a * (1 + K)`): indices into `concat([live_keys, overflow_keys])`.
    """
    B_a, K = cnd_keys.shape
    live_list: List[int] = []
    seen = set()

    # Priority 1: All B_a anchors MUST be live
    for k in anc_keys:
        ki = int(k)
        if ki not in seen:
            seen.add(ki)
            live_list.append(ki)

    # Priority 2: Column-major sweep across sorted candidates (closest positives + hard shell first)
    for col in range(K):
        if len(live_list) >= u_grad_cap:
            break
        for row in range(B_a):
            ki = int(cnd_keys[row, col])
            if ki not in seen:
                seen.add(ki)
                live_list.append(ki)
                if len(live_list) >= u_grad_cap:
                    break

    overflow_list: List[int] = []
    for col in range(K):
        for row in range(B_a):
            ki = int(cnd_keys[row, col])
            if ki not in seen:
                seen.add(ki)
                overflow_list.append(ki)

    live_arr = np.asarray(live_list, dtype=np.int64)
    over_arr = np.asarray(overflow_list, dtype=np.int64)
    all_keys = np.concatenate([live_arr, over_arr], axis=0) if len(over_arr) > 0 else live_arr

    key_to_pos = {int(k): idx for idx, k in enumerate(all_keys)}
    packed = np.concatenate([anc_keys[:, None], cnd_keys], axis=1).reshape(-1)
    inv_idx = np.fromiter((key_to_pos[int(k)] for k in packed), dtype=np.int64, count=len(packed))
    return live_arr, over_arr, inv_idx


# ---------------------------------------------------------------------------
# Stage-2 Single-Forward Wrapper & Loss Functions
# ---------------------------------------------------------------------------

class Stage2ForwardWrapper(nn.Module):
    """
    Single-forward wrapper for `DDP(..., find_unused_parameters=True)`:
      - When `metric` is a string (`TrajMIQ-PerMetric`), returns `(U_grad, D)` FP32.
      - When `metric == "shared_all"` (`TrajMIQ-Shared`), computes `blocks` ONCE and
        returns `{m: (U_grad, D)}` for the requested metrics in ONE forward pass.
    """

    def __init__(self, model: TrajMIQModel, shared_metrics: Sequence[str] = METRIC_NAMES):
        super().__init__()
        self.model = model
        self.shared_metrics = tuple(shared_metrics)

    def forward(
        self,
        b: Dict[str, torch.Tensor],
        metric: Optional[str],
        use_amp: bool,
        amp_dtype: torch.dtype,
    ):
        m = self.model
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            bb_out = m.backbone(
                b["p_tilde"], b["ch3"], b["kin"], b["scalars"], b["mask"],
                je_mask=None, p_iso=b["p_iso"],
                bidirectional_parity=bool(getattr(m, "v3_mode", False)),
            )
        with torch.amp.autocast("cuda", enabled=False):
            psi, blocks = m.head(
                bb_out, b["ch3"], b["scalars"], b["mask"],
                p_iso=b["p_iso"], m_trap=b["m_trap"],
                raw_mbr_iso=b["raw_mbr_iso"], raw_b14=b["raw_b14"],
            )
            if metric == "unweighted_psi":
                return psi.float()
            if metric == "shared_all":
                out_dict: Dict[str, torch.Tensor] = {}
                for mu in self.shared_metrics:
                    emb_mu = m.gates.apply(blocks, metric=None if m.disable_measure_gates else mu)
                    if m.head.posthoc_dense is not None:
                        emb_mu = m.head.posthoc_dense(emb_mu.float())
                    if m.sphere_l2_ablation:
                        ef = emb_mu.float()
                        emb_mu = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    out_dict[mu] = emb_mu
                return out_dict
            eff_m = None if m.disable_measure_gates else metric
            emb = m.gates.apply(blocks, metric=eff_m)
            if m.head.posthoc_dense is not None:
                emb = m.head.posthoc_dense(emb.float())
            if m.sphere_l2_ablation:
                ef = emb.float()
                emb = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            return emb


def build_ndcg_pair_weights(K: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(K, device=device, dtype=torch.float32)
    disc = 1.0 / torch.log2(idx + 2.0)
    w = torch.abs(disc.unsqueeze(1) - disc.unsqueeze(0))
    triu = torch.triu(torch.ones((K, K), device=device, dtype=torch.float32), diagonal=1)
    return w * triu


def compute_stage2_loss(
    emb_anchor: torch.Tensor,     # (B_a, D) FP32 UNNORMALIZED
    emb_cands: torch.Tensor,      # (B_a, K, D) FP32 UNNORMALIZED
    gt_dists_norm: torch.Tensor,  # (B_a, K) FP32 d_tilde = D_gt / sigma_mu (sorted ascending)
    ndcg_w: torch.Tensor,         # (K, K) FP32 upper-triangular NDCG weights
    w_rank: float = 0.5,
    tau: float = 0.10,
) -> Tuple[torch.Tensor, float, float]:
    with torch.amp.autocast("cuda", enabled=False):
        diff = emb_anchor.float().unsqueeze(1) - emb_cands.float()  # (B_a, K, D)
        d_hat = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)       # (B_a, K)
        gt = gt_dists_norm.float()

        l_lin = F.huber_loss(d_hat, gt, delta=0.25)
        l_log = F.huber_loss(
            torch.log(d_hat + 1e-3),
            torch.log(gt.clamp(min=0.0) + 1e-3),
            delta=0.25,
        )
        l_iso = l_lin + 0.5 * l_log

        gt_j = gt.unsqueeze(2)
        gt_k = gt.unsqueeze(1)
        gap_jk = gt_k - gt_j
        valid_pair = (gap_jk > 1e-5).float() * (ndcg_w.unsqueeze(0) > 0).float()
        margin_jk = torch.clamp(0.5 * gap_jk, min=0.0, max=0.25)

        d_hat_j = d_hat.unsqueeze(2)
        d_hat_k = d_hat.unsqueeze(1)
        logits = (d_hat_j - d_hat_k + margin_jk) / tau
        pair_loss = tau * F.softplus(logits)

        weights = ndcg_w.unsqueeze(0) * valid_pair
        denom = weights.sum(dim=(1, 2)).clamp(min=1e-6)
        l_rank = ((pair_loss * weights).sum(dim=(1, 2)) / denom).mean()

        total = l_iso + w_rank * l_rank
        return total, float(l_iso.item()), float(l_rank.item())


def compute_stage2_loss_v3(
    emb_anchor: torch.Tensor,     # (B_a, D) FP32 UNNORMALIZED
    emb_cands: torch.Tensor,      # (B_a, K, D) FP32 UNNORMALIZED
    gt_dists_norm: torch.Tensor,  # (B_a, K) FP32 d_tilde = D_gt / sigma_mu (sorted ascending)
    ndcg_w: torch.Tensor,         # (K, K) FP32 upper-triangular NDCG weights
    w_rank: float = 0.5,
) -> Tuple[torch.Tensor, float, float]:
    """
    TrajMIQ v3 Local-Scale Multi-Horizon Ranking + Exponential Similarity Kernel +
    Metric Calibration Objective:
      1. Detached per-anchor local scale `sigma_loc = clamp(mean(gt[:, :k_ref]), 0.15, 2.0)`
         sharpens dense trajectories (`DTW`/`Frechet`/`ERP` top-10 gaps << global median)
         while preserving homogeneous degree-1 scale gradient on `a_mu`.
      2. Multi-scale ListKL on `(gt_rel, d_hat_rel)` across `tau in {0.08, 0.20, 0.50}`.
      3. Top-focused NDCG pairwise margin loss on `(gt_rel, d_hat_rel)` (`tau_p = 0.08`).
      4. Rank-weighted exponential similarity kernel alignment `exp(-1.2 * d_rel)`
         (stationarity at exact `d_hat == gt`, high sensitivity near `d_rel -> 0`).
      5. Global/local metric calibration on raw `(d_hat, gt)` (`hub_lin + 0.50 * hub_log`
         + far-negative hinge) anchoring `a_mu` for `RelRMSE` and Warm-BnB bounds.
    """
    with torch.amp.autocast("cuda", enabled=False):
        diff = emb_anchor.float().unsqueeze(1) - emb_cands.float()  # (B_a, K, D)
        d_hat = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)       # (B_a, K)
        gt = gt_dists_norm.float().clamp(min=0.0)
        K = gt.shape[1]

        k_ref = min(12, max(1, K // 2))
        raw_sig = gt[:, :k_ref].mean(dim=1, keepdim=True).detach()
        # Smooth C^inf local-scale floor (0.025) preserves sharp top-10 selectivity on
        # heavy-tailed DTW/ERP corpora (where global sigma_mu >> urban top-12 D_gt)
        # while staying bit-identical on Hausdorff/Frechet where raw_sig ~ 0.18-0.30.
        sigma_loc = (0.025 + F.softplus(raw_sig - 0.025, beta=100.0)).clamp(max=2.0)
        gt_rel = gt / sigma_loc
        d_hat_rel = d_hat / sigma_loc

        # 1. Multi-scale ListKL on local-scale normalized distances
        l_list = torch.zeros((), dtype=torch.float32, device=d_hat.device)
        taus = (0.08, 0.20, 0.50)
        for tau_l in taus:
            log_p = F.log_softmax(-gt_rel / tau_l, dim=-1)
            p_t = log_p.exp()
            log_q = F.log_softmax(-d_hat_rel / tau_l, dim=-1)
            kl_tau = tau_l * (p_t * (log_p - log_q)).sum(dim=-1).mean()
            l_list = l_list + kl_tau
        l_list = l_list / float(len(taus))

        # 2. Top-focused NDCG pairwise margin loss on local-scale normalized distances
        gt_j = gt_rel.unsqueeze(2)
        gt_k = gt_rel.unsqueeze(1)
        gap_jk = gt_k - gt_j
        valid_pair = (gap_jk > 1e-5).float() * (ndcg_w.unsqueeze(0) > 0).float()
        margin_jk = torch.clamp(0.55 * gap_jk, min=0.0, max=0.45)
        tau_p = 0.08
        logits = (d_hat_rel.unsqueeze(2) - d_hat_rel.unsqueeze(1) + margin_jk) / tau_p
        pair_loss = tau_p * F.softplus(logits)
        weights = ndcg_w.unsqueeze(0) * valid_pair
        denom = weights.sum(dim=(1, 2)).clamp(min=1e-6)
        l_pair = ((pair_loss * weights).sum(dim=(1, 2)) / denom).mean()

        # 3. Rank-weighted exponential similarity kernel alignment exp(-1.2 * d_rel)
        sim_gt = torch.exp(-1.2 * gt_rel)
        sim_pred = torch.exp(-1.2 * d_hat_rel)
        exp_hub = F.huber_loss(sim_pred, sim_gt, delta=0.20, reduction="none")
        rk_idx = torch.arange(K, device=d_hat.device)
        w_exp = torch.where(
            rk_idx < k_ref,
            torch.full_like(rk_idx, 2.0, dtype=torch.float32),
            torch.where(
                rk_idx < min(K, 2 * k_ref),
                torch.full_like(rk_idx, 1.25, dtype=torch.float32),
                torch.full_like(rk_idx, 0.75, dtype=torch.float32),
            ),
        ).unsqueeze(0)
        l_exp = (w_exp * exp_hub).sum(dim=-1).div(w_exp.sum().clamp(min=1.0)).mean()

        # 4. Raw-scale metric calibration + far-negative push-away hinge (anchors global scale a_mu)
        is_local = (gt <= 2.0).float()
        w_loc = torch.exp(-0.5 * gt) * is_local
        hub_lin = F.huber_loss(d_hat, gt, delta=0.25, reduction="none")
        hub_log = F.huber_loss(
            torch.log(d_hat + 1e-2),
            torch.log(gt + 1e-2),
            delta=0.25,
            reduction="none",
        )
        loc_denom = w_loc.sum().clamp(min=1.0)
        l_cal = (w_loc * (hub_lin + 0.50 * hub_log)).sum() / loc_denom

        is_far = 1.0 - is_local
        far_hinge = F.relu(2.0 - d_hat).square()
        l_far = (is_far * far_hinge).sum() / is_far.sum().clamp(min=1.0)
        l_iso_local = l_cal + 0.5 * l_far

        rank_scale = float(w_rank) / 0.5
        l_rank_combined = rank_scale * (1.50 * l_list + 1.15 * l_pair + 0.85 * l_exp)
        total = l_rank_combined + 0.45 * l_iso_local
        return total, float(l_iso_local.item()), float(l_rank_combined.item())


def compute_pq_subspace_reg(
    z_unique: torch.Tensor,          # (U, D) FP32 unique batch embeddings
    active_block_mask: Sequence[int],
    ch_mask: Optional[torch.Tensor] = None,  # Optional (16, d_sub) structural channel mask
    include_inter: bool = True,
) -> torch.Tensor:
    """
    Rate-distortion Product Quantization subspace regularizer (Theorem 3):
      1. Scale-invariant intra-block log-variance equalization across the active
         channels inside each active subquantizer (prevents intra-codebook collapse
         without fighting MeasureGateBank's block importance scales or structurally
         masked channels such as B14 ch 2 on DTW).
      2. Optional cross-block off-diagonal correlation penalty (`include_inter`).
         Disabled in Stage-2 `v3_mode` so neural blocks are never penalized for
         encoding fine-grained geometric refinements correlated with analytical blocks.
    """
    with torch.amp.autocast("cuda", enabled=False):
        U, D = z_unique.shape
        if U < 8:
            return z_unique.float().sum() * 0.0
        d_sub = D // NUM_HEAD_BLOCKS
        act_ids = [b for b, flag in enumerate(active_block_mask) if int(flag) > 0]
        if len(act_ids) == 0:
            return z_unique.float().sum() * 0.0

        zb = z_unique.float().view(U, NUM_HEAD_BLOCKS, d_sub)[:, act_ids, :]  # (U, B_act, d_sub)
        zc = zb - zb.mean(dim=0, keepdim=True)
        B_act = len(act_ids)

        if ch_mask is not None:
            cm = (ch_mask.to(device=z_unique.device, dtype=torch.float32)[act_ids, :] > 0.5).float()  # (B_act, d_sub)
        else:
            cm = torch.ones((B_act, d_sub), device=z_unique.device, dtype=torch.float32)

        var_bc = zc.square().mean(dim=0) + 1e-5  # (B_act, d_sub)
        log_v = torch.log(var_bc)
        n_ch_b = cm.sum(dim=-1, keepdim=True)  # (B_act, 1)
        mean_log_v = (log_v * cm).sum(dim=-1, keepdim=True) / n_ch_b.clamp(min=1.0)
        valid_blk = (n_ch_b.squeeze(-1) >= 2.0).float()  # need >= 2 active channels for variance spread
        blk_intra = ((log_v - mean_log_v).square() * cm).sum(dim=-1) / n_ch_b.squeeze(-1).clamp(min=1.0)
        l_intra = (blk_intra * valid_blk).sum() / valid_blk.sum().clamp(min=1.0)

        if (not include_inter) or B_act <= 1:
            return l_intra
        cm_flat = cm.reshape(B_act * d_sub)
        act_ch_idx = torch.nonzero(cm_flat > 0.5, as_tuple=False).squeeze(-1)
        if act_ch_idx.numel() <= 1:
            return l_intra
        zc_act = zc.reshape(U, B_act * d_sub)[:, act_ch_idx]
        zn = zc_act / torch.sqrt(zc_act.square().mean(dim=0, keepdim=True) + 1e-5)
        corr = (zn.t() @ zn) / float(U)
        blk_idx = torch.arange(B_act, device=z_unique.device).repeat_interleave(d_sub)[act_ch_idx]
        off_blk = (blk_idx.unsqueeze(1) != blk_idx.unsqueeze(0)).float()
        if off_blk.sum().item() < 1.0:
            return l_intra
        l_inter = (corr.square() * off_blk).sum() / off_blk.sum().clamp(min=1.0)
        return l_intra + l_inter


def _subsample_sorted_pool(
    cand_keys_pool: np.ndarray,
    cand_dists_pool: np.ndarray,
    k_step: int,
    rng: np.random.Generator,
    is_v3: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subsample `k_step` candidates per anchor from a sorted `K_pool` candidate table,
    preserving the closest GT positives and stratified hard/medium/far negatives in
    strictly ascending GT distance order.
    """
    A, K_pool = cand_keys_pool.shape
    if K_pool <= k_step:
        return cand_keys_pool, cand_dists_pool
    k_pos = min(20 if is_v3 else 50, max(4, k_step // 2))
    rem = k_step - k_pos
    k_mid = (rem * 3) // 5
    k_far = rem - k_mid
    mid_hi = min(K_pool, max(k_pos + k_mid, (K_pool * 3) // 5))

    out_k = np.empty((A, k_step), dtype=np.int64)
    out_d = np.empty((A, k_step), dtype=np.float32)
    pos_idx = np.arange(k_pos, dtype=np.int64)
    mid_pool = np.arange(k_pos, mid_hi, dtype=np.int64)
    far_pool = np.arange(mid_hi, K_pool, dtype=np.int64)

    for i in range(A):
        if len(far_pool) >= k_far and len(mid_pool) >= k_mid:
            m_sel = rng.choice(mid_pool, size=k_mid, replace=False) if k_mid > 0 else np.empty(0, dtype=np.int64)
            f_sel = rng.choice(far_pool, size=k_far, replace=False) if k_far > 0 else np.empty(0, dtype=np.int64)
            sel = np.concatenate([pos_idx, m_sel, f_sel])
        else:
            tail_pool = np.arange(k_pos, K_pool, dtype=np.int64)
            t_sel = rng.choice(tail_pool, size=rem, replace=False)
            sel = np.concatenate([pos_idx, t_sel])
        sel.sort()
        out_k[i] = cand_keys_pool[i, sel]
        out_d[i] = cand_dists_pool[i, sel]
    return out_k, out_d


def _sync_ddp_grads_manual(raw_model: nn.Module, world_size: int) -> None:
    """Deterministic DDP gradient all-reduce for multi-chunk GradCache on `wrapper_raw`."""
    inv_ws = 1.0 / float(world_size)
    for p in raw_model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.mul_(inv_ws)


# ---------------------------------------------------------------------------
# Leak-Free Validation HR@10 on `val_range` vs `[0, val_hi)`
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_val_retrieval(
    raw_model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    val_db_ids: np.ndarray,
    val_query_local: np.ndarray,
    val_gt_matrix: np.ndarray,
    metric: str,
    device: torch.device,
) -> Dict[str, float]:
    embs = encode_corpus_subset(raw_model, store, val_db_ids, device=device, metric=metric)
    q_embs = embs[val_query_local]
    # Numerical safety: guard non-finite embeddings cleanly
    q_finite = np.all(np.isfinite(q_embs), axis=1)
    g_finite = np.all(np.isfinite(embs), axis=1)

    q_safe = np.where(np.isfinite(q_embs), q_embs, 0.0)
    g_safe = np.where(np.isfinite(embs), embs, 0.0)
    pred_d = torch.cdist(
        torch.from_numpy(q_safe).double(),
        torch.from_numpy(g_safe).double(),
        p=2.0,
        compute_mode="donot_use_mm_for_euclid_dist",
    ).numpy()

    nq = len(val_query_local)
    k10 = min(10, max(1, len(val_db_ids) - 1))
    k50 = min(50, max(1, len(val_db_ids) - 1))
    hr10, hr50, r10_50 = 0.0, 0.0, 0.0
    for qi in range(nq):
        if not q_finite[qi]:
            continue
        self_col = int(val_query_local[qi])
        t_row = val_gt_matrix[qi].astype(np.float64, copy=True)
        p_row = pred_d[qi].copy()
        p_row[~g_finite] = np.inf
        t_row[self_col] = np.inf
        p_row[self_col] = np.inf
        t_ord = np.argsort(t_row, kind="mergesort")
        p_ord = np.argsort(p_row, kind="mergesort")
        p_top10 = [int(x) for x in p_ord[:k10] if np.isfinite(p_row[x])]
        p_top50 = [int(x) for x in p_ord[:k50] if np.isfinite(p_row[x])]
        t10 = set(t_ord[:k10].tolist())
        t50 = set(t_ord[:k50].tolist())
        hr10 += len(t10 & set(p_top10)) / float(k10)
        hr50 += len(t50 & set(p_top50)) / float(k50)
        r10_50 += len(t10 & set(p_top50)) / float(k10)

    return {
        "val_hr10": hr10 / max(nq, 1),
        "val_hr50": hr50 / max(nq, 1),
        "val_r10_50": r10_50 / max(nq, 1),
    }


def _build_train_coord_transport(
    store: CompactedTrajectoryStore,
    train_range: Tuple[int, int],
    seed: int,
) -> np.ndarray:
    lo, hi = int(train_range[0]), int(train_range[1])
    pt_start = int(store.offsets[lo])
    pt_end = int(store.offsets[hi])
    sub_offsets = store.offsets[lo:hi + 1] - pt_start
    train_sub_store = CompactedTrajectoryStore(
        p_tilde_flat=store.p_tilde_flat[pt_start:pt_end],
        ch3_flat=store.ch3_flat[pt_start:pt_end],
        kin_flat=store.kin_flat[pt_start:pt_end],
        scalars=store.scalars[lo:hi],
        offsets=sub_offsets,
        normalizer=store.normalizer,
        max_len=store.max_len,
        p_iso_flat=store.p_iso_flat[pt_start:pt_end],
        m_trap_flat=store.m_trap_flat[pt_start:pt_end],
        raw_mbr_iso=store.raw_mbr_iso[lo:hi],
        raw_b14=store.raw_b14[lo:hi],
        coord_only=store.coord_only,
    )
    return compute_coord_transport_128(train_sub_store, seed=seed)


# ---------------------------------------------------------------------------
# Two-Pass Exact GradCache & EMA Helpers for TrajMIQ v3
# ---------------------------------------------------------------------------

def _gradcache_forward_psi(
    wrapper_raw: Stage2ForwardWrapper,
    store: CompactedTrajectoryStore,
    u_keys: np.ndarray,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    chunk_sz: int,
    cached_chunks: Optional[List[Tuple[Dict[str, np.ndarray], np.ndarray]]] = None,
) -> Tuple[torch.Tensor, np.ndarray, List[int], List[bool]]:
    """
    Pass 1 of Two-Pass Exact GradCache: length-sort all unique trajectory keys `u_keys`
    to minimize Transformer padding, compute unweighted `Psi(T)` in detached micro-chunks,
    and return `(psi_leaf, order, gids_sorted, revs_sorted)` with `psi_leaf.requires_grad_(True)`.
    When `cached_chunks` is provided, stores `(b_np, order_slice)` to avoid duplicate CPU
    collation in `_gradcache_backward_psi`.
    """
    U = len(u_keys)
    u_gids = u_keys >> 1
    u_revs = (u_keys & 1) != 0
    u_lens = store.offsets[u_gids + 1] - store.offsets[u_gids]
    order = np.argsort(u_lens, kind="mergesort")
    gids_sorted = u_gids[order].tolist()
    revs_sorted = u_revs[order].tolist()
    if cached_chunks is not None:
        cached_chunks.clear()

    D = wrapper_raw.model.embed_dim
    psi_det = torch.empty((U, D), dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, U, chunk_sz):
            end = min(start + chunk_sz, U)
            b_np = store.collate_indices(gids_sorted[start:end], reverse=revs_sorted[start:end])
            ord_sl = order[start:end]
            if cached_chunks is not None:
                cached_chunks.append((b_np, ord_sl))
            b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
            psi_c = wrapper_raw(b, metric="unweighted_psi", use_amp=use_amp, amp_dtype=amp_dtype)
            idx_t = torch.from_numpy(ord_sl).to(device=device, dtype=torch.long)
            psi_det[idx_t] = psi_c.detach().float()
    return psi_det.requires_grad_(True), order, gids_sorted, revs_sorted


def _gradcache_backward_psi(
    wrapper_raw: Stage2ForwardWrapper,
    store: CompactedTrajectoryStore,
    psi_leaf: torch.Tensor,
    order: np.ndarray,
    gids_sorted: List[int],
    revs_sorted: List[bool],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    chunk_sz: int,
    cached_chunks: Optional[List[Tuple[Dict[str, np.ndarray], np.ndarray]]] = None,
) -> None:
    """
    Pass 2 of Two-Pass Exact GradCache: replay length-sorted micro-chunks with autograd
    and accumulate exact gradients `psi_leaf.grad` into `backbone` and `head` parameters.
    """
    if psi_leaf.grad is None:
        return
    psi_grad = psi_leaf.grad.detach()
    if cached_chunks is not None and len(cached_chunks) > 0:
        for b_np, ord_sl in cached_chunks:
            b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
            psi_c = wrapper_raw(b, metric="unweighted_psi", use_amp=use_amp, amp_dtype=amp_dtype)
            if psi_c.requires_grad:
                idx_t = torch.from_numpy(ord_sl).to(device=device, dtype=torch.long)
                torch.autograd.backward(psi_c, grad_tensors=psi_grad[idx_t])
        return
    U = len(order)
    for start in range(0, U, chunk_sz):
        end = min(start + chunk_sz, U)
        b_np = store.collate_indices(gids_sorted[start:end], reverse=revs_sorted[start:end])
        b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        psi_c = wrapper_raw(b, metric="unweighted_psi", use_amp=use_amp, amp_dtype=amp_dtype)
        if psi_c.requires_grad:
            idx_t = torch.from_numpy(order[start:end]).to(device=device, dtype=torch.long)
            torch.autograd.backward(psi_c, grad_tensors=psi_grad[idx_t])


def _singlepass_sorted_psi(
    wrapper_raw: Stage2ForwardWrapper,
    store: CompactedTrajectoryStore,
    live_keys: np.ndarray,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    micro_chunk: int = 80,
) -> torch.Tensor:
    """
    Single-pass length-sorted autograd `Psi(T)` evaluation on `live_keys` for GPUs
    with >= 20 GiB VRAM: eliminates the 2x GradCache forward replay while minimizing
    quadratic Transformer/OARA sequence padding via length sorting.
    """
    U = len(live_keys)
    u_gids = live_keys >> 1
    u_revs = (live_keys & 1) != 0
    u_lens = store.offsets[u_gids + 1] - store.offsets[u_gids]
    order = np.argsort(u_lens, kind="mergesort")
    inv_order = np.empty(U, dtype=np.int64)
    inv_order[order] = np.arange(U, dtype=np.int64)
    gids_sorted = u_gids[order].tolist()
    revs_sorted = u_revs[order].tolist()

    parts: List[torch.Tensor] = []
    for start in range(0, U, micro_chunk):
        end = min(start + micro_chunk, U)
        b_np = store.collate_indices(gids_sorted[start:end], reverse=revs_sorted[start:end])
        b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}
        parts.append(wrapper_raw(b, metric="unweighted_psi", use_amp=use_amp, amp_dtype=amp_dtype))
    psi_sorted = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    inv_t = torch.from_numpy(inv_order).to(device=device, dtype=torch.long)
    return psi_sorted.index_select(0, inv_t)


@torch.no_grad()
def _update_ema_model(ema_model: TrajMIQModel, src_model: TrajMIQModel, global_step: int) -> None:
    decay = min(0.995, float(1 + global_step) / float(10 + global_step))
    for p_ema, p_src in zip(ema_model.parameters(), src_model.parameters()):
        p_ema.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
    for b_ema, b_src in zip(ema_model.buffers(), src_model.buffers()):
        if b_ema.dtype.is_floating_point:
            b_ema.data.copy_(b_src.data)
    ema_model.retract_all_stiefel()


# ---------------------------------------------------------------------------
# Main Stage-2 Specialization Loop (`TrajMIQ-PerMetric`)
# ---------------------------------------------------------------------------

def train_stage2(
    model: nn.Module,
    corpus: RawTrajectoryCorpus,
    store: CompactedTrajectoryStore,
    metric: str,
    train_range: Tuple[int, int],
    val_range: Tuple[int, int],
    out_dir: Path,
    device: torch.device,
    stage1_ckpt_hash: str = "scratch",
    epochs: int = 50,
    anchors_per_step: int = 32,
    u_grad_cap: int = 192,
    max_active_anchors: int = 25000,
    k_candidates: int = 64,
    refresh_every: int = 5,
    lr_backbone: float = 5e-5,
    lr_head: float = 3e-4,
    weight_decay: float = 0.01,
    w_rank: float = 0.5,
    freeze_backbone: bool = False,
    use_coord_cominer: bool = True,
    dense_oracle_matrix: Optional[np.ndarray] = None,
    precomputed_val_gt: Optional[np.ndarray] = None,
    seed: int = 2021,
    rank: int = 0,
    world_size: int = 1,
) -> Path:
    """
    Train one metric-specific TrajMIQ specialization (`metric` in `{hausdorff, dtw, frechet, erp}`)
    and save `stage2_<metric>_best.pt`.
    """
    metric = metric.lower()
    assert metric in METRIC_NAME_TO_ID, f"Unsupported metric: {metric}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model: TrajMIQModel = model.module if hasattr(model, "module") else model  # type: ignore[assignment]
    is_v3 = bool(getattr(raw_model, "v3_mode", False))

    # Mandate dropout = 0.0 across ALL Stage-2 forwards (zero live vs overflow bias!)
    raw_model.set_dropout(0.0)

    # Freeze Stage-1-only predictor heads during Stage-2
    for aux_m in (raw_model.jepa_cross_predictor, raw_model.set_jepa_predictor, raw_model.jepa_predictor, raw_model.scale_head):
        for p in aux_m.parameters():
            p.requires_grad_(False)

    if freeze_backbone:
        for p in raw_model.backbone.parameters():
            p.requires_grad_(False)

    wrapper_raw = Stage2ForwardWrapper(raw_model).to(device)
    is_ddp = dist.is_available() and dist.is_initialized() and world_size > 1
    if is_ddp and not is_v3:
        dev_id = device.index if device.index is not None else torch.cuda.current_device()
        wrapper: nn.Module = torch.nn.parallel.DistributedDataParallel(
            wrapper_raw,
            device_ids=[dev_id],
            output_device=dev_id,
            find_unused_parameters=True,
        )
    else:
        wrapper = wrapper_raw
        if is_ddp:
            with torch.no_grad():
                for p_b in raw_model.parameters():
                    dist.broadcast(p_b, src=0)
                for b_b in raw_model.buffers():
                    dist.broadcast(b_b, src=0)
            raw_model.retract_all_stiefel()

    eff_lr_bb = max(lr_backbone, 1.5e-4) if (is_v3 and not freeze_backbone) else lr_backbone
    eff_lr_head = max(lr_head, 4.5e-4) if is_v3 else lr_head
    eff_wd = min(weight_decay, 1e-4) if is_v3 else weight_decay

    optimizer = TrajMIQHybridOptimizer.from_model(
        raw_model,
        lr_backbone=eff_lr_bb,
        lr_head=eff_lr_head,
        lr_stiefel=eff_lr_head,
        lr_gates=max(eff_lr_head * 1.5, 8e-4) if is_v3 else eff_lr_head,
        weight_decay=eff_wd,
        ambient_stiefel=is_v3,
    )
    warmup_epochs = min(3, max(1, epochs // 10))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_amp = cluster_supports_fast_amp(device)
    use_bf16 = cluster_supports_native_bf16(device) if use_amp else False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (not use_bf16)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_scaler)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_scaler)
    )

    init_bb_params: List[Tuple[nn.Parameter, torch.Tensor]] = []
    w_l2sp_eff = 0.0
    ema_model: Optional[TrajMIQModel] = None
    global_step = 0
    if is_v3:
        if stage1_ckpt_hash != "scratch" and not freeze_backbone:
            init_bb_params = [
                (p, p.detach().clone())
                for n, p in raw_model.backbone.named_parameters()
                if p.requires_grad and "bias_table" not in n.lower()
            ]
            w_l2sp_eff = 2e-5
        ema_model = copy.deepcopy(raw_model).to(device)
        ema_model.eval()
        for p_e in ema_model.parameters():
            p_e.requires_grad_(False)
        ema_model.retract_all_stiefel()

    train_ids = np.arange(int(train_range[0]), int(train_range[1]), dtype=np.int64)
    N_train = len(train_ids)

    # Validation pool: STRICTLY train + val = [0, val_hi) — NEVER touches test!
    val_lo, val_hi = int(val_range[0]), int(val_range[1])
    val_db_ids = np.arange(0, val_hi, dtype=np.int64)
    val_query_ids = np.arange(val_lo, val_hi, dtype=np.int64)
    val_query_local = val_query_ids

    flat_xy_all, offsets_all = corpus.slice_xy_packed(None)
    if precomputed_val_gt is not None:
        val_gt = np.asarray(precomputed_val_gt[val_lo:val_hi, :val_hi], dtype=np.float32)
    else:
        t_v0 = time.time()
        val_gt = compute_query_to_db(
            flat_xy_all,
            offsets_all,
            val_query_ids,
            val_db_ids,
            METRIC_NAME_TO_ID[metric],
            store.normalizer.erp_gap_lon,
            store.normalizer.erp_gap_lat,
        )
        if rank == 0:
            print(f"[Stage2:{metric}] Computed exact val GT ({val_gt.shape}) in {time.time()-t_v0:.2f}s", flush=True)

    ct_train_vecs = None
    if use_coord_cominer and dense_oracle_matrix is None:
        t_ct = time.time()
        ct_train_vecs = _build_train_coord_transport(store, train_range, seed=seed)
        if rank == 0:
            print(f"[Stage2:{metric}] Built train-only Coord-Transport index ({ct_train_vecs.shape}) in {time.time()-t_ct:.2f}s", flush=True)

    s1_train_vecs = None
    if is_v3 and dense_oracle_matrix is None and ((not is_ddp) or rank == 0):
        s1_train_vecs = encode_corpus_subset(raw_model, store, train_ids, device=device, metric=None, reverse=False)

    oracle = SparsePairDistanceOracle(
        corpus=corpus,
        metric=metric,
        erp_gap_lon=store.normalizer.erp_gap_lon,
        erp_gap_lat=store.normalizer.erp_gap_lat,
    )

    # Static sigma_mu computed ONCE before Stage 2 on 50,000 fixed-seed train pairs!
    if dense_oracle_matrix is not None:
        pos_vals = dense_oracle_matrix[np.triu_indices(N_train, k=1)]
        sigma_mu = float(max(np.median(pos_vals[pos_vals > 1e-8]), 1e-6))
    else:
        sigma_mu = estimate_static_sigma_mu(oracle, train_ids, n_pairs=min(50000, max(1000, N_train * 8)), seed=42)

    is_directed = metric != "hausdorff"
    max_avail = max(1, (2 * N_train - 1) if is_directed else (N_train - 1))
    if dense_oracle_matrix is not None:
        max_avail = max(1, N_train - 1)

    if is_v3 and dense_oracle_matrix is None:
        eff_refresh = min(refresh_every, 2)
        target_pool = min(128, max(k_candidates, N_train // 2))
        k_pool = min(max(k_candidates, target_pool), max_avail)
        k_eff = min(k_candidates, 48, k_pool)
    else:
        eff_refresh = refresh_every
        k_pool = min(k_candidates, max_avail)
        k_eff = k_pool

    exact_top_train: Optional[np.ndarray] = None
    if is_v3 and dense_oracle_matrix is None and N_train <= max(max_active_anchors, 50000) and ((not is_ddp) or rank == 0):
        t_bnb = time.time()
        k_bnb_tr = min(32, max(1, N_train - 1), max(8, k_pool // 2))
        s1_for_bnb = s1_train_vecs
        if s1_for_bnb is not None and not raw_model.disable_measure_gates:
            ch_m_bnb = raw_model.gates.get_channel_mask(metric).detach().cpu().numpy().reshape(1, -1).astype(np.float32)
            s1_for_bnb = np.ascontiguousarray(s1_for_bnb * ch_m_bnb, dtype=np.float32)
        exact_top_train = _precompute_exact_train_positives(
            corpus=corpus,
            oracle=oracle,
            train_ids=train_ids,
            metric=metric,
            k_top=k_bnb_tr,
            ct_train_vecs=ct_train_vecs,
            s1_train_vecs=s1_for_bnb,
        )
        if rank == 0:
            print(
                f"[Stage2:{metric}] Precomputed exact train top-{exact_top_train.shape[1]} positives "
                f"via PackedSTRTreeIndex in {time.time()-t_bnb:.2f}s (oracle_calls={oracle.oracle_calls:,})",
                flush=True,
            )

    ndcg_w = build_ndcg_pair_weights(k_eff, device=device)
    active_pq_mask = (
        [1] * NUM_HEAD_BLOCKS
        if raw_model.disable_measure_gates
        else list(STRUCTURAL_BLOCK_MASKS_V3[metric])
    )
    gc_chunk = max(32, min(u_grad_cap, 192 if is_v3 else 128))
    vram_bytes = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    if is_v3 and device.type == "cuda":
        if vram_bytes < 14 * (1024 ** 3):
            gc_chunk = min(gc_chunk, 48)
        elif vram_bytes < 24 * (1024 ** 3):
            gc_chunk = min(gc_chunk, 96)
    is_v3_bank = bool(is_v3 and N_train > 256)
    v3_single_pass = bool(is_v3_bank and device.type == "cuda" and vram_bytes >= 20 * (1024 ** 3))
    if is_v3_bank:
        if device.type == "cuda" and vram_bytes < 14 * (1024 ** 3):
            eff_u_cap = min(u_grad_cap, 144)
        else:
            eff_u_cap = min(max(u_grad_cap, 160), 176)
    else:
        eff_u_cap = u_grad_cap
    bank_micro = 96 if (device.type == "cuda" and vram_bytes < 14 * (1024 ** 3)) else 256

    best_val_hr10 = -1.0
    best_val_tuple = (-1.0, -1.0, -1.0)
    best_ckpt_path = out_dir / f"stage2_{metric}_best.pt"
    history = []

    active_local_idx = np.arange(min(N_train, max_active_anchors), dtype=np.int64)
    pool_keys = np.zeros((len(active_local_idx), k_pool), dtype=np.int64)
    pool_dists = np.zeros((len(active_local_idx), k_pool), dtype=np.float32)

    for ep in range(epochs):
        t_ep = time.time()

        if ep % eff_refresh == 0:
            t_m0 = time.time()
            if N_train > max_active_anchors:
                n_shards = math.ceil(N_train / max_active_anchors)
                shard_id = (ep // eff_refresh) % n_shards
                lo_s = shard_id * max_active_anchors
                hi_s = min(N_train, lo_s + max_active_anchors)
                active_local_idx = np.arange(lo_s, hi_s, dtype=np.int64)
            else:
                active_local_idx = np.arange(N_train, dtype=np.int64)

            A_cur = len(active_local_idx)
            pool_keys = np.empty((A_cur, k_pool), dtype=np.int64)
            pool_dists = np.empty((A_cur, k_pool), dtype=np.float32)

            # Mine on Rank 0 and broadcast compact (A, k_pool) arrays to all DDP ranks
            if (not is_ddp) or rank == 0:
                if dense_oracle_matrix is not None:
                    pool_keys, pool_dists, _ = mine_dense_oracle_ablation(
                        dense_oracle_matrix, train_ids, k_total=k_pool, seed=seed + ep
                    )
                else:
                    pool_keys, pool_dists = mine_subquadratic_candidates(
                        raw_model=raw_model,
                        store=store,
                        oracle=oracle,
                        train_ids=train_ids,
                        active_local_idx=active_local_idx,
                        ct_train_vecs=ct_train_vecs,
                        metric=metric,
                        device=device,
                        k_total=k_pool,
                        use_coord_cominer=use_coord_cominer,
                        seed=seed + ep,
                        s1_train_vecs=s1_train_vecs,
                        exact_top_local=exact_top_train[active_local_idx] if exact_top_train is not None else None,
                    )
            if is_ddp:
                ck_t = torch.from_numpy(pool_keys).to(device)
                cd_t = torch.from_numpy(pool_dists).to(device)
                dist.broadcast(ck_t, src=0)
                dist.broadcast(cd_t, src=0)
                pool_keys = ck_t.cpu().numpy()
                pool_dists = cd_t.cpu().numpy()

            if rank == 0:
                n2_pairs = N_train * (N_train - 1) // 2
                frac_pct = 100.0 * oracle.oracle_calls / max(1, n2_pairs)
                print(
                    f"[Stage2:{metric} ep {ep+1:03d}] Mined {len(active_local_idx)}x{k_pool} pool (step_k={k_eff}) in {time.time()-t_m0:.2f}s "
                    f"| sigma_static={sigma_mu:.4f} | cumulative_oracle_calls={oracle.oracle_calls:,} ({frac_pct:.2f}% of N^2)",
                    flush=True,
                )

        if k_pool > k_eff:
            cand_keys, cand_dists = _subsample_sorted_pool(
                pool_keys,
                pool_dists,
                k_step=k_eff,
                rng=np.random.default_rng(seed + 104729 * ep + 17),
                is_v3=is_v3,
            )
        else:
            cand_keys, cand_dists = pool_keys, pool_dists

        wrapper.train()
        raw_model.set_dropout(0.0)
        A = len(active_local_idx)
        rng = np.random.default_rng(seed + 7919 * ep)
        step_anchors = min(anchors_per_step, 48) if is_v3 else anchors_per_step
        hilb_bkt = min(48, max(4, step_anchors)) if is_v3 else min(8, max(1, anchors_per_step // 4))
        perm_a = build_hilbert_anchor_order(
            store, train_ids[active_local_idx], bucket_size=hilb_bkt, rng=rng
        )
        b_a_eff = min(step_anchors, A)
        per_step = b_a_eff * world_size
        if len(perm_a) < per_step:
            perm_a = np.tile(perm_a, math.ceil(per_step / max(1, len(perm_a))))
        n_steps = max(1, len(perm_a) // per_step)
        perm_a = perm_a[:n_steps * per_step].reshape(n_steps, world_size, b_a_eff)

        if not is_v3:
            ep_all_keys = np.unique(
                np.concatenate([(2 * train_ids[active_local_idx])[:, None], cand_keys], axis=1)
            )
            emb_bank = encode_keyed_subset(
                raw_model, store, ep_all_keys, device=device,
                metric=metric, use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=256,
            )
            psi_bank = torch.empty((0, raw_model.embed_dim), device=device)
        elif is_v3_bank:
            ep_all_keys = np.unique(
                np.concatenate([(2 * train_ids[active_local_idx])[:, None], cand_keys], axis=1)
            )
            emb_bank = torch.empty((0, raw_model.embed_dim), device=device)
            psi_bank = encode_keyed_unweighted_psi(
                raw_model, store, ep_all_keys, device=device,
                use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=bank_micro,
            )
        else:
            ep_all_keys = np.empty(0, dtype=np.int64)
            emb_bank = torch.empty((0, raw_model.embed_dim), device=device)
            psi_bank = torch.empty((0, raw_model.embed_dim), device=device)

        ep_loss, ep_iso, ep_rank, avg_live, avg_over = 0.0, 0.0, 0.0, 0.0, 0.0

        for step_i in range(n_steps):
            loc_rows = perm_a[step_i, rank]
            anc_gids = train_ids[active_local_idx[loc_rows]]
            anc_keys = 2 * anc_gids
            cnd_k = cand_keys[loc_rows]
            d_tilde_np = cand_dists[loc_rows] / sigma_mu

            if is_v3:
                if is_v3_bank and step_i > 0 and step_i % 64 == 0:
                    psi_bank = encode_keyed_unweighted_psi(
                        raw_model, store, ep_all_keys, device=device,
                        use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=bank_micro,
                    )

                optimizer.zero_grad(set_to_none=True)
                gc_cache: List[Tuple[Dict[str, np.ndarray], np.ndarray]] = []
                order = np.empty(0, dtype=np.int64)
                gids_s: List[int] = []
                revs_s: List[bool] = []

                if is_v3_bank:
                    live_k, over_k, inv_idx = partition_live_and_overflow_keys(
                        anc_keys, cnd_k, u_grad_cap=eff_u_cap
                    )
                    avg_live += len(live_k)
                    avg_over += len(over_k)
                    if v3_single_pass:
                        psi_live = _singlepass_sorted_psi(
                            wrapper_raw, store, live_k, device, use_amp, amp_dtype, micro_chunk=80
                        )
                    else:
                        psi_live, order, gids_s, revs_s = _gradcache_forward_psi(
                            wrapper_raw, store, live_k, device, use_amp, amp_dtype, gc_chunk, cached_chunks=gc_cache
                        )
                    if len(over_k) > 0:
                        over_pos = torch.from_numpy(np.searchsorted(ep_all_keys, over_k)).to(
                            device=device, dtype=torch.long
                        )
                        psi_over = psi_bank[over_pos].detach()
                        psi_all = torch.cat([psi_live, psi_over], dim=0)
                    else:
                        psi_all = psi_live
                    psi_pq_src = psi_live
                else:
                    flat_k = np.concatenate([anc_keys[:, None], cnd_k], axis=1).reshape(-1)
                    live_k, inv_idx = np.unique(flat_k, return_inverse=True)
                    avg_live += len(live_k)
                    psi_live, order, gids_s, revs_s = _gradcache_forward_psi(
                        wrapper_raw, store, live_k, device, use_amp, amp_dtype, gc_chunk, cached_chunks=gc_cache
                    )
                    psi_all = psi_live
                    psi_pq_src = psi_live

                blocks_all = list(psi_all.chunk(NUM_HEAD_BLOCKS, dim=-1))
                eff_m = None if raw_model.disable_measure_gates else metric
                u_embs = raw_model.gates.apply(blocks_all, metric=eff_m)
                if raw_model.head.posthoc_dense is not None:
                    u_embs = raw_model.head.posthoc_dense(u_embs.float())
                if raw_model.sphere_l2_ablation:
                    uf = u_embs.float()
                    u_embs = uf / uf.norm(dim=-1, keepdim=True).clamp(min=1e-8)

                inv_t = torch.from_numpy(inv_idx).to(device=device, dtype=torch.long)
                gathered = u_embs[inv_t].view(b_a_eff, 1 + k_eff, raw_model.embed_dim)
                gt_norm_t = torch.from_numpy(d_tilde_np).to(device=device, dtype=torch.float32)

                loss_main, l_iso_v, l_rank_v = compute_stage2_loss_v3(
                    gathered[:, 0, :], gathered[:, 1:, :], gt_norm_t, ndcg_w=ndcg_w, w_rank=w_rank
                )
                loss_pq = (
                    torch.zeros((), dtype=torch.float32, device=device)
                    if (raw_model.sphere_l2_ablation or raw_model.head.posthoc_dense is not None)
                    else compute_pq_subspace_reg(
                        u_embs[: len(live_k)],
                        active_pq_mask,
                        ch_mask=None,
                        include_inter=False,
                    )
                )
                loss = loss_main + (0.02 if is_v3 else 0.01) * loss_pq

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if not (is_v3_bank and v3_single_pass):
                    _gradcache_backward_psi(
                        wrapper_raw, store, psi_live, order, gids_s, revs_s, device, use_amp, amp_dtype, gc_chunk,
                        cached_chunks=gc_cache,
                    )
                    gc_cache.clear()

                if w_l2sp_eff > 0.0 and len(init_bb_params) > 0:
                    l2sp = 0.5 * w_l2sp_eff * sum((p - p0).square().sum() for p, p0 in init_bb_params)
                    if use_scaler:
                        scaler.scale(l2sp).backward()
                    else:
                        l2sp.backward()

                if is_ddp:
                    _sync_ddp_grads_manual(raw_model, world_size)

                step_ran = True
                if use_scaler:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                    local_ok = 1 if torch.isfinite(grad_norm) else 0
                    if is_ddp:
                        ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        local_ok = int(ok_t.item())
                    if local_ok == 1:
                        scaler.step(optimizer)
                    else:
                        step_ran = False
                    scaler.update()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                    local_ok = 1 if torch.isfinite(grad_norm) else 0
                    if is_ddp:
                        ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        local_ok = int(ok_t.item())
                    if local_ok == 1:
                        optimizer.step()
                    else:
                        step_ran = False

                if step_ran:
                    raw_model.retract_all_stiefel()
                    if ema_model is not None:
                        global_step += 1
                        _update_ema_model(ema_model, raw_model, global_step)
                if is_v3_bank:
                    live_pos_v3 = torch.from_numpy(np.searchsorted(ep_all_keys, live_k)).to(
                        device=device, dtype=torch.long
                    )
                    psi_bank[live_pos_v3] = psi_live.detach().float()

                ep_loss += float(loss.item())
                ep_iso += l_iso_v
                ep_rank += l_rank_v
                continue

            if step_i > 0 and step_i % 64 == 0:
                emb_bank = encode_keyed_subset(
                    raw_model, store, ep_all_keys, device=device,
                    metric=metric, use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=256,
                )

            live_k, over_k, inv_idx = partition_live_and_overflow_keys(
                anc_keys, cnd_k, u_grad_cap=u_grad_cap
            )
            avg_live += len(live_k)
            avg_over += len(over_k)

            optimizer.zero_grad(set_to_none=True)

            # 1. Fast detached lookup of `U_overflow` from live-updated epoch `emb_bank`
            if len(over_k) > 0:
                over_pos = torch.from_numpy(np.searchsorted(ep_all_keys, over_k)).to(
                    device=device, dtype=torch.long
                )
                over_embs = emb_bank[over_pos].detach()
            else:
                over_embs = None

            # 2. Single live DDP forward on `live_k` (`len(live_k) <= u_grad_cap`)
            live_gids = (live_k >> 1).tolist()
            live_revs = ((live_k & 1) != 0).tolist()
            b_np = store.collate_indices(live_gids, reverse=live_revs)
            b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}

            live_embs = wrapper(b, metric=metric, use_amp=use_amp, amp_dtype=amp_dtype)
            all_embs = torch.cat([live_embs, over_embs], dim=0) if over_embs is not None else live_embs

            inv_t = torch.from_numpy(inv_idx).to(device=device, dtype=torch.long)
            gathered = all_embs[inv_t].view(b_a_eff, 1 + k_eff, raw_model.embed_dim)
            emb_anc = gathered[:, 0, :]
            emb_cnd = gathered[:, 1:, :]

            gt_norm_t = torch.from_numpy(d_tilde_np).to(device=device, dtype=torch.float32)
            loss, l_iso_v, l_rank_v = compute_stage2_loss(
                emb_anc, emb_cnd, gt_norm_t, ndcg_w=ndcg_w, w_rank=w_rank
            )

            step_ran = True
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                local_ok = 1 if torch.isfinite(grad_norm) else 0
                if is_ddp:
                    ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                    local_ok = int(ok_t.item())
                if local_ok == 1:
                    scaler.step(optimizer)
                else:
                    step_ran = False
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                local_ok = 1 if torch.isfinite(grad_norm) else 0
                if is_ddp:
                    ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                    local_ok = int(ok_t.item())
                if local_ok == 1:
                    optimizer.step()
                else:
                    step_ran = False

            if step_ran:
                raw_model.retract_all_stiefel()

            live_pos = torch.from_numpy(np.searchsorted(ep_all_keys, live_k)).to(
                device=device, dtype=torch.long
            )
            emb_bank[live_pos] = live_embs.detach().float()

            ep_loss += float(loss.item())
            ep_iso += l_iso_v
            ep_rank += l_rank_v

        scheduler.step()
        ep_loss /= n_steps
        ep_iso /= n_steps
        ep_rank /= n_steps
        avg_live /= n_steps
        avg_over /= n_steps

        if (ep + 1) % 2 == 0 or ep == 0 or (ep + 1) == epochs:
            if rank == 0:
                val_m = evaluate_val_retrieval(
                    raw_model=raw_model,
                    store=store,
                    val_db_ids=val_db_ids,
                    val_query_local=val_query_local,
                    val_gt_matrix=val_gt,
                    metric=metric,
                    device=device,
                )
                save_model = raw_model
                if is_v3 and ema_model is not None:
                    val_m_ema = evaluate_val_retrieval(
                        raw_model=ema_model,
                        store=store,
                        val_db_ids=val_db_ids,
                        val_query_local=val_query_local,
                        val_gt_matrix=val_gt,
                        metric=metric,
                        device=device,
                    )
                    ema_tuple = (val_m_ema["val_hr10"], val_m_ema["val_hr50"], val_m_ema["val_r10_50"])
                    raw_tuple = (val_m["val_hr10"], val_m["val_hr50"], val_m["val_r10_50"])
                    if ema_tuple >= raw_tuple:
                        val_m = val_m_ema
                        save_model = ema_model

                cur_val_tuple = (val_m["val_hr10"], val_m["val_hr50"], val_m["val_r10_50"])
                improved = cur_val_tuple > best_val_tuple
                if improved:
                    best_val_tuple = cur_val_tuple
                    best_val_hr10 = val_m["val_hr10"]
                    g_vec, a_val = save_model.gates.get_gates(metric)
                    w_ch = save_model.gates.get_effective_channel_weights(metric)
                    torch.save(
                        {
                            "epoch": ep + 1,
                            "metric": metric,
                            "v3_mode": is_v3,
                            "stage1_ckpt_hash": stage1_ckpt_hash,
                            "model_state_dict": save_model.state_dict(),
                            "normalizer": store.normalizer.to_dict(),
                            "val_metrics": val_m,
                            "sigma_mu": sigma_mu,
                            "oracle_calls": oracle.oracle_calls,
                            "gate_weights": (g_vec * a_val).detach().cpu().tolist(),
                            "channel_weights": w_ch.detach().cpu().tolist(),
                            "raw_block_gates": g_vec.detach().cpu().tolist(),
                            "global_scale": float(a_val.item()),
                            "embed_dim": save_model.embed_dim,
                            "d_model": save_model.d_model,
                            "d_set": save_model.d_set,
                            "n_layers": int(len(save_model.backbone.layers)),
                            "n_heads": int(save_model.backbone.n_heads),
                            "d_ff": int(save_model.backbone.layers[0].ffn.w_down.in_features),
                            "coord_only": save_model.coord_only,
                            "use_stiefel_qr": bool(save_model.head.use_stiefel_qr),
                            "use_gauss_lobatto": bool(save_model.head.use_gauss_lobatto),
                            "zero_dyadic_blocks": bool(save_model.head.zero_dyadic_blocks),
                            "zero_mass_blocks": bool(save_model.head.zero_mass_blocks),
                            "posthoc_dense_ablation": bool(save_model.head.posthoc_dense is not None),
                            "disable_measure_gates": bool(save_model.disable_measure_gates),
                            "sphere_l2_ablation": bool(save_model.sphere_l2_ablation),
                            "seed": seed,
                        },
                        best_ckpt_path,
                    )
                ortho_err = save_model.head.max_stiefel_ortho_error()
                rec = {
                    "epoch": ep + 1,
                    "loss": round(ep_loss, 5),
                    "loss_iso": round(ep_iso, 5),
                    "loss_rank": round(ep_rank, 5),
                    "avg_live_keys": round(avg_live, 1),
                    "avg_overflow_keys": round(avg_over, 1),
                    "oracle_calls": oracle.oracle_calls,
                    "max_stiefel_ortho_err": ortho_err,
                    **{k: round(v, 5) for k, v in val_m.items()},
                    "best": improved,
                    "time_s": round(time.time() - t_ep, 2),
                }
                history.append(rec)
                print(
                    f"[Stage2:{metric} ep {ep+1:03d}/{epochs}] loss={ep_loss:.4f} "
                    f"(iso={ep_iso:.4f} rank={ep_rank:.4f} U_live={avg_live:.0f} U_over={avg_over:.0f}) "
                    f"| val_HR@10={100*val_m['val_hr10']:.2f}% HR@50={100*val_m['val_hr50']:.2f}% "
                    f"R10@50={100*val_m['val_r10_50']:.2f}% ortho={ortho_err:.2e} "
                    f"{'*BEST*' if improved else ''} ({time.time()-t_ep:.1f}s)",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

    if rank == 0:
        with open(out_dir / f"stage2_{metric}_history.json", "w") as f:
            json.dump(history, f, indent=2)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return best_ckpt_path


# ---------------------------------------------------------------------------
# Single-Forward Multi-Metric `TrajMIQ-Shared` Training (Section 4.6)
# ---------------------------------------------------------------------------

def shared_validation_gt(
    corpus: RawTrajectoryCorpus,
    store: CompactedTrajectoryStore,
    val_query_ids: np.ndarray,
    val_db_ids: np.ndarray,
    metrics: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Use the same exact validation-only labels for preflight and fitting."""
    flat_xy_all, offsets_all = corpus.slice_xy_packed(None)
    return {
        m: compute_query_to_db(
            flat_xy_all, offsets_all, val_query_ids, val_db_ids,
            METRIC_NAME_TO_ID[m], store.normalizer.erp_gap_lon, store.normalizer.erp_gap_lat,
        )
        for m in metrics
    }


def _shared_gradient_cap(requested: int, use_bank: bool, device_type: str, vram_bytes: int) -> int:
    if not use_bank:
        return requested
    limit = 144 if device_type == 'cuda' and vram_bytes < 14 * (1024 ** 3) else 208
    return min(requested, limit)


def train_stage2_shared(
    model: nn.Module,
    corpus: RawTrajectoryCorpus,
    store: CompactedTrajectoryStore,
    train_range: Tuple[int, int],
    val_range: Tuple[int, int],
    out_dir: Path,
    device: torch.device,
    stage1_ckpt_hash: str = "scratch",
    epochs: int = 50,
    anchors_per_metric: int = 8,
    u_grad_cap: int = 192,
    max_active_anchors: int = 25000,
    k_candidates: int = 48,
    refresh_every: int = 5,
    lr_backbone: float = 5e-5,
    lr_head: float = 3e-4,
    weight_decay: float = 0.01,
    w_rank: float = 0.5,
    use_coord_cominer: bool = True,
    seed: int = 2021,
    rank: int = 0,
    world_size: int = 1,
    validation_observer: Optional[Callable] = None,
    train_metrics: Sequence[str] = METRIC_NAMES,
    selection_metrics: Optional[Sequence[str]] = None,
    qat_pq: bool = False,
) -> Path:
    """
    Train ONE shared `TrajMIQModel` and save `stage2_shared_best.pt`. By default
    train and select on all four measures. The optional subsets retain the full
    architecture, canonical metric IDs and the same anchors per measure per step.
    Both internal validation and the observer see only `selection_metrics`.
    """
    train_metrics = tuple(train_metrics)
    selection_metrics = train_metrics if selection_metrics is None else tuple(selection_metrics)
    if not train_metrics or train_metrics != tuple(m for m in METRIC_NAMES if m in train_metrics):
        raise ValueError("train_metrics must be a nonempty canonical subset of METRIC_NAMES")
    if not selection_metrics or selection_metrics != tuple(m for m in train_metrics if m in selection_metrics):
        raise ValueError("selection_metrics must be a nonempty canonical subset of train_metrics")
    if selection_metrics != METRIC_NAMES:
        # The manual GradCache all-reduce materializes gradients for unused gates.
        if rank != 0 or world_size != 1 or (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            raise ValueError("Shared metric subsets require single-process training")
    metric_weight = 1.0 / len(train_metrics)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model: TrajMIQModel = model.module if hasattr(model, "module") else model  # type: ignore[assignment]
    is_v3 = bool(getattr(raw_model, "v3_mode", False))
    raw_model.set_dropout(0.0)

    for aux_m in (raw_model.jepa_cross_predictor, raw_model.set_jepa_predictor, raw_model.jepa_predictor, raw_model.scale_head):
        for p in aux_m.parameters():
            p.requires_grad_(False)

    wrapper_raw = Stage2ForwardWrapper(raw_model, shared_metrics=train_metrics).to(device)
    is_ddp = dist.is_available() and dist.is_initialized() and world_size > 1
    if is_ddp and not is_v3:
        dev_id = device.index if device.index is not None else torch.cuda.current_device()
        wrapper: nn.Module = torch.nn.parallel.DistributedDataParallel(
            wrapper_raw,
            device_ids=[dev_id],
            output_device=dev_id,
            find_unused_parameters=True,
        )
    else:
        wrapper = wrapper_raw
        if is_ddp:
            with torch.no_grad():
                for p_b in raw_model.parameters():
                    dist.broadcast(p_b, src=0)
                for b_b in raw_model.buffers():
                    dist.broadcast(b_b, src=0)
            raw_model.retract_all_stiefel()

    eff_lr_bb = max(lr_backbone, 1.5e-4) if is_v3 else lr_backbone
    eff_lr_head = max(lr_head, 4.5e-4) if is_v3 else lr_head
    eff_wd = min(weight_decay, 1e-4) if is_v3 else weight_decay

    optimizer = TrajMIQHybridOptimizer.from_model(
        raw_model,
        lr_backbone=eff_lr_bb,
        lr_head=eff_lr_head,
        lr_stiefel=eff_lr_head,
        lr_gates=max(eff_lr_head * 2.0, 1.2e-3) if is_v3 else eff_lr_head,
        weight_decay=eff_wd,
        ambient_stiefel=is_v3,
    )
    warmup_epochs = min(3, max(1, epochs // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (float(ep + 1) / warmup_epochs) if ep < warmup_epochs else (
            0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup_epochs) / max(1, epochs - warmup_epochs)))
        ),
    )

    use_amp = cluster_supports_fast_amp(device)
    use_bf16 = cluster_supports_native_bf16(device) if use_amp else False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (not use_bf16)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_scaler)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_scaler)
    )

    init_bb_params: List[Tuple[nn.Parameter, torch.Tensor]] = []
    w_l2sp_eff = 0.0
    ema_model: Optional[TrajMIQModel] = None
    global_step = 0
    if is_v3:
        if stage1_ckpt_hash != "scratch":
            init_bb_params = [
                (p, p.detach().clone())
                for n, p in raw_model.backbone.named_parameters()
                if p.requires_grad and "bias_table" not in n.lower()
            ]
            w_l2sp_eff = 2e-5
        ema_model = copy.deepcopy(raw_model).to(device)
        ema_model.eval()
        for p_e in ema_model.parameters():
            p_e.requires_grad_(False)
        ema_model.retract_all_stiefel()

    train_ids = np.arange(int(train_range[0]), int(train_range[1]), dtype=np.int64)
    N_train = len(train_ids)
    val_lo, val_hi = int(val_range[0]), int(val_range[1])
    val_db_ids = np.arange(0, val_hi, dtype=np.int64)
    val_query_ids = np.arange(val_lo, val_hi, dtype=np.int64)

    oracles = {
        m: SparsePairDistanceOracle(corpus, m, store.normalizer.erp_gap_lon, store.normalizer.erp_gap_lat)
        for m in train_metrics
    }
    sigmas = {
        m: estimate_static_sigma_mu(oracles[m], train_ids, n_pairs=min(50000, max(1000, N_train * 8)), seed=42 + METRIC_NAME_TO_ID[m])
        for m in train_metrics
    }
    val_gts = shared_validation_gt(corpus, store, val_query_ids, val_db_ids, selection_metrics)
    ct_train_vecs = _build_train_coord_transport(store, train_range, seed=seed) if use_coord_cominer else None
    s1_train_vecs = (
        encode_corpus_subset(raw_model, store, train_ids, device=device, metric=None, reverse=False)
        if (is_v3 and ((not is_ddp) or rank == 0))
        else None
    )

    max_avail = max(1, N_train - 1)
    if is_v3:
        eff_refresh = min(refresh_every, 2)
        target_pool = min(128, max(k_candidates, N_train // 2))
        k_pool = min(max(k_candidates, target_pool), max_avail)
        k_eff = min(k_candidates, 40, k_pool)
    else:
        eff_refresh = refresh_every
        k_pool = min(k_candidates, max_avail)
        k_eff = k_pool
    ndcg_w = build_ndcg_pair_weights(k_eff, device=device)
    gc_chunk = max(32, min(u_grad_cap, 192 if is_v3 else 128))
    vram_bytes = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
    if is_v3 and device.type == "cuda":
        if vram_bytes < 14 * (1024 ** 3):
            gc_chunk = min(gc_chunk, 48)
        elif vram_bytes < 24 * (1024 ** 3):
            gc_chunk = min(gc_chunk, 96)
    is_v3_bank = bool(is_v3 and N_train > 256)
    v3_single_pass = bool(is_v3_bank and device.type == "cuda" and vram_bytes >= 20 * (1024 ** 3))
    # The cap determines which keys receive gradients, not just chunking.
    # Never enlarge a controlled training budget on a device with more memory.
    eff_u_cap_sh = _shared_gradient_cap(u_grad_cap, is_v3_bank, device.type, vram_bytes)
    bank_micro_sh = 96 if (device.type == "cuda" and vram_bytes < 14 * (1024 ** 3)) else 256

    exact_top_by_m: Dict[str, np.ndarray] = {}
    if is_v3 and N_train <= max(max_active_anchors, 50000) and ((not is_ddp) or rank == 0):
        k_bnb_sh = min(32, max(1, N_train - 1), max(8, k_pool // 2))
        for m in train_metrics:
            s1_m_sh = s1_train_vecs
            if s1_m_sh is not None and not raw_model.disable_measure_gates:
                ch_m_sh = raw_model.gates.get_channel_mask(m).detach().cpu().numpy().reshape(1, -1).astype(np.float32)
                s1_m_sh = np.ascontiguousarray(s1_m_sh * ch_m_sh, dtype=np.float32)
            exact_top_by_m[m] = _precompute_exact_train_positives(
                corpus=corpus,
                oracle=oracles[m],
                train_ids=train_ids,
                metric=m,
                k_top=k_bnb_sh,
                ct_train_vecs=ct_train_vecs,
                s1_train_vecs=s1_m_sh,
            )

    best_mean_hr10 = -1.0
    best_shared_tuple = (-1.0, -1.0, -1.0)
    best_ckpt_path = out_dir / "stage2_shared_best.pt"
    history = []
    attempted_steps = 0
    anchors_seen_per_metric = 0

    active_local_idx = np.arange(min(N_train, max_active_anchors), dtype=np.int64)
    pool_keys_m: Dict[str, np.ndarray] = {}
    pool_dists_m: Dict[str, np.ndarray] = {}

    # Optional Tied-Encoder QAT-PQ state (opt-in qat_pq=True; epochs 0..1 continuous warmup,
    # ep==2 initializes C_qat from K-means on forward train Psi, ep>=2 trains hard-ADC with STE).
    qat_C: Optional[nn.Parameter] = None
    qat_C_ema: Optional[torch.Tensor] = None
    qat_v_b: Optional[torch.Tensor] = None
    qat_book_opt: Optional[torch.optim.Optimizer] = None
    qat_book_sched: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    qat_block_idx = torch.arange(NUM_HEAD_BLOCKS, device=device)
    if qat_pq:
        assert is_v3 and raw_model.embed_dim == 128 and not raw_model.disable_measure_gates
        assert not raw_model.sphere_l2_ablation and raw_model.head.posthoc_dense is None

    for ep in range(epochs):
        t_ep = time.time()
        if qat_pq and ep == 2 and qat_C is None:
            import faiss as _faiss
            from .eval import _make_quiet_pq as _mk_pq
            raw_model.eval()
            with torch.no_grad():
                psi_init = encode_keyed_unweighted_psi(
                    raw_model, store, 2 * train_ids, device=device,
                    use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=bank_micro_sh,
                ).detach().cpu().numpy().astype(np.float32)
            _faiss.omp_set_num_threads(1)
            _pq = _mk_pq(_faiss, 128, 16, 8)
            _pq.pq.cp.seed = 2021
            _pq.pq.cp.niter = 25
            _pq.pq.cp.nredo = 1
            _pq.pq.cp.min_points_per_centroid = 1
            _pq.train(np.ascontiguousarray(psi_init))
            c0_np = _faiss.vector_to_array(_pq.pq.centroids).reshape(16, 256, 8).copy()
            c0_t = torch.from_numpy(c0_np).to(device=device, dtype=torch.float32)
            qat_C = nn.Parameter(c0_t.clone())
            qat_C_ema = c0_t.clone()
            psi_b0 = torch.from_numpy(psi_init.reshape(-1, 16, 8)).to(device=device, dtype=torch.float32)
            qat_v_b = torch.clamp(((psi_b0 - psi_b0.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean(dim=0), min=1e-6)
            qat_book_opt = torch.optim.SGD([qat_C], lr=3e-4, momentum=0.0, weight_decay=0.0)
            est_qat_steps = max(1, (epochs - 2) * max(1, len(active_local_idx) // max(1, anchors_per_metric)))
            qat_book_sched = torch.optim.lr_scheduler.CosineAnnealingLR(qat_book_opt, T_max=est_qat_steps, eta_min=3e-5)
            raw_model.train()
            print(f"[QAT-PQ] Initialized 16x256x8 book at ep=2 (v_b mean={float(qat_v_b.mean().item()):.4f})", flush=True)
        if ep % eff_refresh == 0:
            if N_train > max_active_anchors:
                n_shards = math.ceil(N_train / max_active_anchors)
                shard_id = (ep // eff_refresh) % n_shards
                lo_s = shard_id * max_active_anchors
                hi_s = min(N_train, lo_s + max_active_anchors)
                active_local_idx = np.arange(lo_s, hi_s, dtype=np.int64)
            else:
                active_local_idx = np.arange(N_train, dtype=np.int64)
            A_cur = len(active_local_idx)

            for m in train_metrics:
                ck = np.empty((A_cur, k_pool), dtype=np.int64)
                cd = np.empty((A_cur, k_pool), dtype=np.float32)
                if (not is_ddp) or rank == 0:
                    ck, cd = mine_subquadratic_candidates(
                        raw_model, store, oracles[m], train_ids, active_local_idx,
                        ct_train_vecs, m, device=device, k_total=k_pool,
                        use_coord_cominer=use_coord_cominer, seed=seed + ep,
                        s1_train_vecs=s1_train_vecs,
                        exact_top_local=exact_top_by_m[m][active_local_idx] if m in exact_top_by_m else None,
                    )
                if is_ddp:
                    ck_t = torch.from_numpy(ck).to(device)
                    cd_t = torch.from_numpy(cd).to(device)
                    dist.broadcast(ck_t, src=0)
                    dist.broadcast(cd_t, src=0)
                    ck, cd = ck_t.cpu().numpy(), cd_t.cpu().numpy()
                pool_keys_m[m] = ck
                pool_dists_m[m] = cd

        cand_keys_m: Dict[str, np.ndarray] = {}
        cand_dists_m: Dict[str, np.ndarray] = {}
        for m in train_metrics:
            if k_pool > k_eff:
                cand_keys_m[m], cand_dists_m[m] = _subsample_sorted_pool(
                    pool_keys_m[m],
                    pool_dists_m[m],
                    k_step=k_eff,
                    rng=np.random.default_rng(seed + 104729 * ep + 31 * (METRIC_NAME_TO_ID[m] + 1)),
                    is_v3=is_v3,
                )
            else:
                cand_keys_m[m], cand_dists_m[m] = pool_keys_m[m], pool_dists_m[m]

        wrapper.train()
        raw_model.set_dropout(0.0)
        A = len(active_local_idx)
        rng = np.random.default_rng(seed + 7919 * ep)
        b_m = min(anchors_per_metric, A)
        hilb_bkt_sh = min(48, max(8, b_m)) if is_v3 else 8
        perm_a = build_hilbert_anchor_order(store, train_ids[active_local_idx], bucket_size=hilb_bkt_sh, rng=rng)
        per_step = b_m * world_size
        if len(perm_a) < per_step:
            perm_a = np.tile(perm_a, math.ceil(per_step / max(1, len(perm_a))))
        n_steps = max(1, len(perm_a) // per_step)
        perm_a = perm_a[:n_steps * per_step].reshape(n_steps, world_size, b_m)

        if not is_v3:
            ep_all_keys = np.unique(
                np.concatenate(
                    [(2 * train_ids[active_local_idx])[:, None]] + [cand_keys_m[m] for m in train_metrics],
                    axis=1,
                )
            )
            emb_bank_by_m = encode_keyed_shared_subset(
                raw_model, store, ep_all_keys, device=device,
                use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=256, metrics=train_metrics,
            )
            psi_bank_sh = torch.empty((0, raw_model.embed_dim), device=device)
        elif is_v3_bank:
            ep_all_keys = np.unique(
                np.concatenate(
                    [(2 * train_ids[active_local_idx])[:, None]] + [cand_keys_m[m] for m in train_metrics],
                    axis=1,
                )
            )
            emb_bank_by_m = {}
            psi_bank_sh = encode_keyed_unweighted_psi(
                raw_model, store, ep_all_keys, device=device,
                use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=bank_micro_sh,
            )
        else:
            ep_all_keys = np.empty(0, dtype=np.int64)
            emb_bank_by_m = {}
            psi_bank_sh = torch.empty((0, raw_model.embed_dim), device=device)

        bank_refresh_sh = max(48, n_steps // 3)
        ep_loss = 0.0
        for step_i in range(n_steps):
            loc_rows = perm_a[step_i, rank]
            anc_gids = train_ids[active_local_idx[loc_rows]]
            anc_keys_single = 2 * anc_gids
            # Use the same b_m anchors for every metric, stacked in metric-major order.
            anc_keys_all = np.tile(anc_keys_single, len(train_metrics))
            cnd_keys_all = np.concatenate([cand_keys_m[m][loc_rows] for m in train_metrics], axis=0)

            if is_v3:
                if is_v3_bank and step_i > 0 and step_i % bank_refresh_sh == 0:
                    psi_bank_sh = encode_keyed_unweighted_psi(
                        raw_model, store, ep_all_keys, device=device,
                        use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=bank_micro_sh,
                    )

                optimizer.zero_grad(set_to_none=True)
                gc_cache_sh: List[Tuple[Dict[str, np.ndarray], np.ndarray]] = []
                order = np.empty(0, dtype=np.int64)
                gids_s: List[int] = []
                revs_s: List[bool] = []

                if is_v3_bank:
                    live_k, over_k, inv_idx = partition_live_and_overflow_keys(
                        anc_keys_all, cnd_keys_all, u_grad_cap=eff_u_cap_sh
                    )
                    if v3_single_pass:
                        psi_live = _singlepass_sorted_psi(
                            wrapper_raw, store, live_k, device, use_amp, amp_dtype, micro_chunk=96
                        )
                    else:
                        psi_live, order, gids_s, revs_s = _gradcache_forward_psi(
                            wrapper_raw, store, live_k, device, use_amp, amp_dtype, gc_chunk, cached_chunks=gc_cache_sh
                        )
                    if len(over_k) > 0:
                        over_pos = torch.from_numpy(np.searchsorted(ep_all_keys, over_k)).to(
                            device=device, dtype=torch.long
                        )
                        psi_over = psi_bank_sh[over_pos].detach()
                        psi_all = torch.cat([psi_live, psi_over], dim=0)
                    else:
                        psi_all = psi_live
                    psi_pq_sh = psi_live
                else:
                    flat_k = np.concatenate([anc_keys_all[:, None], cnd_keys_all], axis=1).reshape(-1)
                    live_k, inv_idx = np.unique(flat_k, return_inverse=True)
                    psi_live, order, gids_s, revs_s = _gradcache_forward_psi(
                        wrapper_raw, store, live_k, device, use_amp, amp_dtype, gc_chunk, cached_chunks=gc_cache_sh
                    )
                    psi_all = psi_live
                    psi_pq_sh = psi_live

                blocks_all = list(psi_all.chunk(NUM_HEAD_BLOCKS, dim=-1))
                inv_by_m = inv_idx.reshape(len(train_metrics), b_m * (1 + k_eff))

                qat_active = (qat_pq and qat_C is not None)
                loss_vq = torch.zeros((), dtype=torch.float32, device=device)
                if qat_active:
                    assert qat_C is not None and qat_v_b is not None
                    if qat_book_opt is not None:
                        qat_book_opt.zero_grad(set_to_none=True)
                    X_q = psi_all.float().reshape(-1, 16, 8)
                    L_live = int(psi_live.size(0))
                    with torch.no_grad():
                        # Unweighted Euclidean assignment shared across all 4 measures
                        d2_q = (X_q.detach()[:, :, None, :] - qat_C.detach()[None, :, :, :]).square().sum(-1)
                        a_q = d2_q.argmin(-1)  # (U, 16)
                    H_q = qat_C[qat_block_idx, a_q]  # (U, 16, 8) live centroid gather
                    # Hard forward + unit STE to live X and direct task grad to selected C; detach overflow!
                    Z_q = torch.cat((H_q[:L_live] + (X_q[:L_live] - X_q[:L_live].detach()), H_q[L_live:].detach()), dim=0).reshape(-1, 128)
                    # Normalized VQ codebook + commitment anchor on unique live entries
                    loss_vq = (
                        0.10 * ((H_q[:L_live] - X_q[:L_live].detach()).square().sum(-1) / qat_v_b[None, :]).mean()
                        + 0.025 * ((X_q[:L_live] - H_q[:L_live].detach()).square().sum(-1) / qat_v_b[None, :]).mean()
                    )

                loss_main = torch.zeros((), dtype=torch.float32, device=device)
                for m_idx, m in enumerate(train_metrics):
                    if qat_active:
                        w_m = raw_model.gates.get_effective_channel_weights(m).reshape(128)
                        inv_t = torch.from_numpy(inv_by_m[m_idx]).to(device=device, dtype=torch.long).view(b_m, 1 + k_eff)
                        q_m = psi_all[inv_t[:, 0]].float() * w_m
                        d_m = Z_q[inv_t[:, 1:]] * w_m
                        gt_t = torch.from_numpy(cand_dists_m[m][loc_rows] / sigmas[m]).to(device=device, dtype=torch.float32)
                        lm, _, _ = compute_stage2_loss_v3(q_m, d_m, gt_t, ndcg_w=ndcg_w, w_rank=w_rank)
                    else:
                        u_m = raw_model.gates.apply(blocks_all, metric=None if raw_model.disable_measure_gates else m)
                        if raw_model.head.posthoc_dense is not None:
                            u_m = raw_model.head.posthoc_dense(u_m.float())
                        if raw_model.sphere_l2_ablation:
                            uf = u_m.float()
                            u_m = uf / uf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        inv_t = torch.from_numpy(inv_by_m[m_idx]).to(device=device, dtype=torch.long)
                        gath = u_m[inv_t].view(b_m, 1 + k_eff, raw_model.embed_dim)
                        gt_t = torch.from_numpy(cand_dists_m[m][loc_rows] / sigmas[m]).to(device=device, dtype=torch.float32)
                        lm, _, _ = compute_stage2_loss_v3(gath[:, 0, :], gath[:, 1:, :], gt_t, ndcg_w=ndcg_w, w_rank=w_rank)
                    loss_main = loss_main + metric_weight * lm

                loss_pq = (
                    torch.zeros((), dtype=torch.float32, device=device)
                    if (raw_model.sphere_l2_ablation or raw_model.head.posthoc_dense is not None)
                    else compute_pq_subspace_reg(psi_pq_sh, [1] * NUM_HEAD_BLOCKS, include_inter=False)
                )
                loss_sum = loss_main + 0.01 * loss_pq + loss_vq

                if use_scaler:
                    scaler.scale(loss_sum).backward()
                else:
                    loss_sum.backward()

                if not (is_v3_bank and v3_single_pass):
                    _gradcache_backward_psi(
                        wrapper_raw, store, psi_live, order, gids_s, revs_s, device, use_amp, amp_dtype, gc_chunk,
                        cached_chunks=gc_cache_sh,
                    )
                    gc_cache_sh.clear()

                if w_l2sp_eff > 0.0 and len(init_bb_params) > 0:
                    l2sp = 0.5 * w_l2sp_eff * sum((p - p0).square().sum() for p, p0 in init_bb_params)
                    if use_scaler:
                        scaler.scale(l2sp).backward()
                    else:
                        l2sp.backward()

                if is_ddp:
                    _sync_ddp_grads_manual(raw_model, world_size)

                step_ran = True
                if use_scaler:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                    local_ok = 1 if torch.isfinite(grad_norm) else 0
                    if is_ddp:
                        ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        local_ok = int(ok_t.item())
                    if local_ok == 1:
                        scaler.step(optimizer)
                    else:
                        step_ran = False
                    scaler.update()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                    local_ok = 1 if torch.isfinite(grad_norm) else 0
                    if is_ddp:
                        ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                        local_ok = int(ok_t.item())
                    if local_ok == 1:
                        optimizer.step()
                    else:
                        step_ran = False

                if step_ran:
                    if qat_active and qat_C is not None and qat_book_opt is not None:
                        c_gnorm = torch.nn.utils.clip_grad_norm_([qat_C], max_norm=1.0)
                        if torch.isfinite(c_gnorm):
                            qat_book_opt.step()
                            if qat_book_sched is not None:
                                qat_book_sched.step()
                    raw_model.retract_all_stiefel()
                    if ema_model is not None:
                        global_step += 1
                        _update_ema_model(ema_model, raw_model, global_step)
                        if qat_active and qat_C is not None and qat_C_ema is not None:
                            ema_dec = min(0.995, (1.0 + global_step) / (10.0 + global_step))
                            with torch.no_grad():
                                qat_C_ema.mul_(ema_dec).add_(qat_C.detach(), alpha=1.0 - ema_dec)
                if is_v3_bank:
                    live_pos_sh = torch.from_numpy(np.searchsorted(ep_all_keys, live_k)).to(
                        device=device, dtype=torch.long
                    )
                    psi_bank_sh[live_pos_sh] = psi_live.detach().float()

                ep_loss += float(loss_sum.item())
                continue

            if step_i > 0 and step_i % 64 == 0:
                emb_bank_by_m = encode_keyed_shared_subset(
                    raw_model, store, ep_all_keys, device=device,
                    use_amp=use_amp, amp_dtype=amp_dtype, micro_batch=256, metrics=train_metrics,
                )

            live_k, over_k, inv_idx = partition_live_and_overflow_keys(
                anc_keys_all, cnd_keys_all, u_grad_cap=u_grad_cap
            )

            optimizer.zero_grad(set_to_none=True)

            # Fast detached overflow lookup per metric from live-updated `emb_bank_by_m`
            if len(over_k) > 0:
                over_pos = torch.from_numpy(np.searchsorted(ep_all_keys, over_k)).to(
                    device=device, dtype=torch.long
                )
                over_by_m = {m: emb_bank_by_m[m][over_pos].detach() for m in train_metrics}
            else:
                over_by_m = {}

            live_gids = (live_k >> 1).tolist()
            live_revs = ((live_k & 1) != 0).tolist()
            b_np = store.collate_indices(live_gids, reverse=live_revs)
            b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}

            # SINGLE live DDP forward returning the requested gated embeddings.
            live_by_m = wrapper(b, metric="shared_all", use_amp=use_amp, amp_dtype=amp_dtype)

            inv_by_m = inv_idx.reshape(len(train_metrics), b_m * (1 + k_eff))
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            for m_idx, m in enumerate(train_metrics):
                all_m = torch.cat([live_by_m[m], over_by_m[m]], dim=0) if len(over_k) > 0 else live_by_m[m]
                inv_t = torch.from_numpy(inv_by_m[m_idx]).to(device=device, dtype=torch.long)
                gath = all_m[inv_t].view(b_m, 1 + k_eff, raw_model.embed_dim)
                gt_t = torch.from_numpy(cand_dists_m[m][loc_rows] / sigmas[m]).to(device=device, dtype=torch.float32)
                lm, _, _ = compute_stage2_loss(gath[:, 0, :], gath[:, 1:, :], gt_t, ndcg_w=ndcg_w, w_rank=w_rank)
                loss_sum = loss_sum + metric_weight * lm

            step_ran = True
            if use_scaler:
                scaler.scale(loss_sum).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                local_ok = 1 if torch.isfinite(grad_norm) else 0
                if is_ddp:
                    ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                    local_ok = int(ok_t.item())
                if local_ok == 1:
                    scaler.step(optimizer)
                else:
                    step_ran = False
                scaler.update()
            else:
                loss_sum.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                local_ok = 1 if torch.isfinite(grad_norm) else 0
                if is_ddp:
                    ok_t = torch.tensor(local_ok, device=device, dtype=torch.int32)
                    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                    local_ok = int(ok_t.item())
                if local_ok == 1:
                    optimizer.step()
                else:
                    step_ran = False

            if step_ran:
                global_step += 1
                raw_model.retract_all_stiefel()

            live_pos = torch.from_numpy(np.searchsorted(ep_all_keys, live_k)).to(
                device=device, dtype=torch.long
            )
            for m in train_metrics:
                emb_bank_by_m[m][live_pos] = live_by_m[m].detach().float()

            ep_loss += float(loss_sum.item())

        scheduler.step()
        ep_loss /= n_steps
        attempted_steps += n_steps
        anchors_seen_per_metric += n_steps * per_step

        if (ep + 1) % 2 == 0 or ep == 0 or (ep + 1) == epochs:
            if rank == 0:
                progress = {
                    "train_metrics": train_metrics,
                    "selection_metrics": selection_metrics,
                    "oracle_calls": {m: oracles[m].oracle_calls for m in train_metrics},
                    "attempted_steps": attempted_steps,
                    "optimizer_steps": global_step,
                    "anchors_seen_per_metric": anchors_seen_per_metric,
                    "effective_gradient_cap": eff_u_cap_sh,
                    "candidate_pool": k_pool,
                    "candidates_per_anchor": k_eff,
                }
                val_by_m = {
                    m: evaluate_val_retrieval(raw_model, store, val_db_ids, val_query_ids, val_gts[m], m, device)
                    for m in selection_metrics
                }
                mean_hr10 = float(np.mean([val_by_m[m]["val_hr10"] for m in selection_metrics]))
                mean_hr50 = float(np.mean([val_by_m[m]["val_hr50"] for m in selection_metrics]))
                mean_r10_50 = float(np.mean([val_by_m[m]["val_r10_50"] for m in selection_metrics]))
                cur_sh_tuple = (mean_hr10, mean_hr50, mean_r10_50)
                save_model = raw_model
                if is_v3 and ema_model is not None:
                    val_by_m_ema = {
                        m: evaluate_val_retrieval(ema_model, store, val_db_ids, val_query_ids, val_gts[m], m, device)
                        for m in selection_metrics
                    }
                    mean_hr10_ema = float(np.mean([val_by_m_ema[m]["val_hr10"] for m in selection_metrics]))
                    mean_hr50_ema = float(np.mean([val_by_m_ema[m]["val_hr50"] for m in selection_metrics]))
                    mean_r10_50_ema = float(np.mean([val_by_m_ema[m]["val_r10_50"] for m in selection_metrics]))
                    ema_sh_tuple = (mean_hr10_ema, mean_hr50_ema, mean_r10_50_ema)
                    if ema_sh_tuple >= cur_sh_tuple:
                        val_by_m = val_by_m_ema
                        mean_hr10 = mean_hr10_ema
                        cur_sh_tuple = ema_sh_tuple
                        save_model = ema_model

                # Optional paired selection study. Both raw/EMA candidates are scored
                # at the same validation steps; the default FP32 policy is unchanged.
                if validation_observer is not None:
                    for kind, candidate in (("raw", raw_model), ("ema", ema_model)):
                        if candidate is not None:
                            if qat_pq and qat_C is not None:
                                candidate._qat_book = (
                                    qat_C.detach().cpu().numpy().copy()
                                    if kind == "raw" or qat_C_ema is None
                                    else qat_C_ema.detach().cpu().numpy().copy()
                                )
                            else:
                                candidate._qat_book = None
                            validation_observer(ep + 1, kind, candidate, val_gts)
                improved = cur_sh_tuple > best_shared_tuple
                if improved:
                    best_shared_tuple = cur_sh_tuple
                    best_mean_hr10 = mean_hr10
                    torch.save(
                        {
                            "epoch": ep + 1,
                            "metric": "shared",
                            "v3_mode": is_v3,
                            "stage1_ckpt_hash": stage1_ckpt_hash,
                            "model_state_dict": save_model.state_dict(),
                            "normalizer": store.normalizer.to_dict(),
                            "val_metrics_by_metric": val_by_m,
                            "mean_val_hr10": mean_hr10,
                            "sigmas": sigmas,
                            **progress,
                            "embed_dim": save_model.embed_dim,
                            "d_model": save_model.d_model,
                            "d_set": save_model.d_set,
                            "n_layers": int(len(save_model.backbone.layers)),
                            "n_heads": int(save_model.backbone.n_heads),
                            "d_ff": int(save_model.backbone.layers[0].ffn.w_down.in_features),
                            "coord_only": save_model.coord_only,
                            "use_stiefel_qr": bool(save_model.head.use_stiefel_qr),
                            "use_gauss_lobatto": bool(save_model.head.use_gauss_lobatto),
                            "zero_dyadic_blocks": bool(save_model.head.zero_dyadic_blocks),
                            "zero_mass_blocks": bool(save_model.head.zero_mass_blocks),
                            "posthoc_dense_ablation": bool(save_model.head.posthoc_dense is not None),
                            "disable_measure_gates": bool(save_model.disable_measure_gates),
                            "sphere_l2_ablation": bool(save_model.sphere_l2_ablation),
                            "seed": seed,
                        },
                        best_ckpt_path,
                    )
                rec = {
                    "epoch": ep + 1,
                    "loss": round(ep_loss, 5),
                    "mean_val_hr10": round(mean_hr10, 5),
                    **progress,
                    **{f"{m}_hr10": round(val_by_m[m]["val_hr10"], 5) for m in selection_metrics},
                    "best": improved,
                    "time_s": round(time.time() - t_ep, 2),
                }
                history.append(rec)
                print(
                    f"[Stage2:SHARED ep {ep+1:03d}/{epochs}] loss={ep_loss:.4f} | "
                    f"mean_HR@10={100*mean_hr10:.2f}% "
                    + " ".join(f"{m}={100*val_by_m[m]['val_hr10']:.1f}%" for m in selection_metrics)
                    + f" {'*BEST*' if improved else ''} ({time.time()-t_ep:.1f}s)",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

    if rank == 0:
        with open(out_dir / "stage2_shared_history.json", "w") as f:
            json.dump(history, f, indent=2)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return best_ckpt_path
