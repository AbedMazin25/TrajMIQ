"""
Million-Scale FAISS Indexing, Packed STR-Tree Admissible Branch-and-Bound,
Shared 4-Metric Weighted-ADC PQ16, and Filter-and-Refine Systems Benchmark
for TrajMIQ v2.6 (PVLDB Vol. 20).

Evaluates database scaling across N_db in {10K, 100K, 500K, 1,000,000} real
Porto trajectories (`porto_1m/packed_trajs.npz`) on held-out unseen queries:
  1. Exact Brute-Force Numba DP (multi-core throughput)
  2. Packed STR-Tree Admissible Branch-and-Bound (`PackedSTRTreeIndex`, IEEE-754
     `fastmath=False`, ULP safety `(1 - 1e-11)`, verified `HR@10 == 1.0000`)
  3. FAISS ANN Index Families (trained strictly on train split, reporting BOTH
     T=1 p50/p95/p99 ms/query tail latencies AND T=16 batch QPS):
       - IndexFlatL2 (512 B/traj -> 488.28 MiB @ 1M)
       - IndexHNSWFlat (M=32, efSearch in {32, 64, 128, 256})
       - IndexPQ (M=16, 8 bits -> 16 B/traj = 15.26 MiB @ 1M!)
       - IndexIVFPQ (M=16, 8 bits, nprobe in {16, 32, 64})
  4. TrajMIQ Filter-and-Refine (`HNSW32 + Exact-C` & `IVFPQ16 + Exact-C`)
  5. Controlled 4-Arm Theorem 3 Quantization Test (`Aligned_PQ16`, `Rot_PQ16`,
     `Aligned_OPQ16`, `Rot_OPQ16`)
  6. Optional `--shared-ckpt`: Single `16 B/traj` Shared PQ16 + Indirect Shared
     `IndexIVFPQ(..., by_residual=False)` serving ALL 4 metrics via Weighted-ADC!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple

import faiss
import numba as nb
import numpy as np
import torch

_HERE = Path.cwd()

from trajmiq.experiments._distance_kernels import compute_query_to_db
from trajmiq.core.constants import METRIC_NAME_TO_ID
from trajmiq.core.eval import (
    _make_quiet_opq,
    _make_quiet_pq,
    _weighted_adc_topk_numba,
    compute_geometry_diagnostics,
    encode_trips,
)
from trajmiq.core.exact_bnb import PackedSTRTreeIndex, metric2d_ieee
from trajmiq.core.head import TrajMIQModel
from trajmiq.core.preprocess import CompactedTrajectoryStore
from trajmiq.training import prepare_or_load_dataset_cache


@nb.njit(fastmath=False, boundscheck=False)
def _rerank_candidates_single_query(
    qid: int,
    cand_row: np.ndarray,
    k_out: int,
    metric_id: int,
    gx: float,
    gy: float,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """IEEE-754 exact DP reranking of FAISS top-C candidates for a single query."""
    C = cand_row.shape[0]
    dists = np.empty(C, dtype=np.float64)
    a = flat_xy[offsets[qid] : offsets[qid + 1]]
    for c in range(C):
        cid = cand_row[c]
        if cid < 0 or cid == qid:
            dists[c] = 1e30
        else:
            b = flat_xy[offsets[cid] : offsets[cid + 1]]
            dists[c] = metric2d_ieee(a, b, metric_id, gx, gy)
    order = np.argsort(dists)
    n_take = k_out if k_out < C else C
    out = np.full(k_out, -1, dtype=np.int64)
    for k in range(n_take):
        if dists[order[k]] < 1e29:
            out[k] = cand_row[order[k]]
    return out


def _compute_recall_metrics(pred_top50: np.ndarray, gt_top50: np.ndarray) -> Dict[str, float]:
    Q = gt_top50.shape[0]
    hr1 = np.zeros(Q, dtype=np.float64)
    hr10 = np.zeros(Q, dtype=np.float64)
    hr50 = np.zeros(Q, dtype=np.float64)
    r10_50 = np.zeros(Q, dtype=np.float64)
    for i in range(Q):
        p = [int(x) for x in pred_top50[i] if x >= 0]
        g = gt_top50[i]
        hr1[i] = 1.0 if (len(p) > 0 and p[0] == int(g[0])) else 0.0
        hr10[i] = len(set(p[:10]).intersection(set(g[:10].tolist()))) / 10.0
        hr50[i] = len(set(p[:50]).intersection(set(g[:50].tolist()))) / 50.0
        r10_50[i] = len(set(p[:50]).intersection(set(g[:10].tolist()))) / 10.0
    return {
        "HR@1": float(np.mean(hr1)),
        "HR@10": float(np.mean(hr10)),
        "HR@50": float(np.mean(hr50)),
        "R10@50": float(np.mean(r10_50)),
    }


def _strip_self_and_take50(nn_ids: np.ndarray, query_ids: np.ndarray) -> np.ndarray:
    Q = len(query_ids)
    out = np.full((Q, 50), -1, dtype=np.int64)
    for i in range(Q):
        qid = int(query_ids[i])
        filtered = [int(x) for x in nn_ids[i] if x >= 0 and int(x) != qid][:50]
        out[i, : len(filtered)] = filtered
    return out


def _measure_faiss_latencies(
    search_fn_single: Callable[[np.ndarray], np.ndarray],
    search_fn_batch: Callable[[np.ndarray], np.ndarray],
    q_vec: np.ndarray,
    n_threads_batch: int = 16,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Measure BOTH T=1 per-query latency distribution (p50/p95/p99/mean ms)
    AND T=n_threads_batch multi-threaded batch throughput (QPS).
    """
    Q = q_vec.shape[0]
    prev_threads = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(1)
        # Warm-up 2 queries
        for w in range(min(2, Q)):
            _ = search_fn_single(q_vec[w : w + 1])
        lat_ms = np.empty(Q, dtype=np.float64)
        nn_rows = []
        for i in range(Q):
            t0 = time.perf_counter()
            row = search_fn_single(q_vec[i : i + 1])
            lat_ms[i] = (time.perf_counter() - t0) * 1000.0
            nn_rows.append(row[0])
        nn_all = np.stack(nn_rows, axis=0)

        faiss.omp_set_num_threads(n_threads_batch)
        _ = search_fn_batch(q_vec[: min(8, Q)])
        tb0 = time.perf_counter()
        _ = search_fn_batch(q_vec)
        batch_sec = max(time.perf_counter() - tb0, 1e-9)
    finally:
        faiss.omp_set_num_threads(prev_threads)

    return nn_all, {
        "t1_mean_ms": float(np.mean(lat_ms)),
        "t1_p50_ms": float(np.percentile(lat_ms, 50)),
        "t1_p95_ms": float(np.percentile(lat_ms, 95)),
        "t1_p99_ms": float(np.percentile(lat_ms, 99)),
        "batch_qps_t16": float(Q / batch_sec),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="TrajMIQ v2.6 1M-Scale FAISS & Packed STR-Tree BnB Benchmark")
    ap.add_argument("--dataset", type=str, default="porto_1m")
    ap.add_argument("--ckpt", type=str, required=True, help="Trained TrajMIQ Stage-2 checkpoint")
    ap.add_argument("--shared-ckpt", type=str, default=None, help="Optional TrajMIQ-Shared checkpoint")
    ap.add_argument("--metric", type=str, required=True, choices=["dtw", "hausdorff", "frechet", "erp"])
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--train-end", type=int, default=50000)
    ap.add_argument("--n-queries", type=int, default=200)
    ap.add_argument("--db-sizes", nargs="+", type=int, default=[10000, 100000, 500000, 1000000])
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--full-kinematics", action="store_true")
    ap.add_argument("--data-dir", type=str, default=str(_HERE / "data"))
    ap.add_argument("--results-root", type=str, default=str(_HERE / "results" / "faiss_1m"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_dir = Path(args.results_root) / args.run_id
    res_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    eff_coord_only = bool(ckpt.get("coord_only", not args.full_kinematics))
    args.full_kinematics = not eff_coord_only

    max_db = max(args.db_sizes)
    eff_train_end = min(args.train_end, max(1000, max_db - args.n_queries))
    corpus, normalizer, store, _ = prepare_or_load_dataset_cache(
        dataset=args.dataset,
        data_root=Path(args.data_dir),
        train_end=eff_train_end,
        max_len=args.max_len,
        n_subset=None if (args.dataset.lower() == "porto_1m" and max_db >= 1000000) else max_db,
        coord_only=eff_coord_only,
    )
    N_total = corpus.n_trajs
    print(f"[FAISS-1M] Loaded {N_total} trajectories (hash={normalizer.preproc_hash})", flush=True)

    eff_embed_dim = int(ckpt.get("embed_dim", args.embed_dim))
    eff_d_model = int(ckpt.get("d_model", 256))
    eff_d_set = int(ckpt.get("d_set", 128))
    args.embed_dim = eff_embed_dim
    model = TrajMIQModel(
        d_model=eff_d_model,
        d_set=eff_d_set,
        n_layers=int(ckpt.get("n_layers", 4)),
        n_heads=int(ckpt.get("n_heads", 4)),
        d_ff=int(ckpt.get("d_ff", 768)),
        embed_dim=eff_embed_dim,
        r_clip=normalizer.r_clip,
        l0_scale=normalizer.l0_scale,
        l_arc0_scale=normalizer.l_arc0_scale,
        t0_scale=normalizer.t0_scale,
        v0_scale=normalizer.v0_scale,
        erp_gap_iso=(float(normalizer.erp_gap_iso[0]), float(normalizer.erp_gap_iso[1])),
        coord_only=eff_coord_only,
        use_stiefel_qr=bool(ckpt.get("use_stiefel_qr", True)),
        use_gauss_lobatto=bool(ckpt.get("use_gauss_lobatto", True)),
        zero_dyadic_blocks=bool(ckpt.get("zero_dyadic_blocks", False)),
        zero_mass_blocks=bool(ckpt.get("zero_mass_blocks", False)),
        posthoc_dense_ablation=bool(ckpt.get("posthoc_dense_ablation", False)),
        disable_measure_gates=bool(ckpt.get("disable_measure_gates", False)),
        sphere_l2_ablation=bool(ckpt.get("sphere_l2_ablation", False)),
        v3_mode=bool(ckpt.get("v3_mode", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    z_all, encode_wall_sec = encode_trips(
        model, store, device=device, metric=args.metric, batch_size=512
    )
    encode_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"[FAISS-1M] Encoded {N_total} trajectories into {z_all.shape} in {encode_wall_sec:.2f}s "
        f"({N_total / max(encode_wall_sec, 1e-6):.0f} traj/s, peak VRAM {encode_vram_mb:.1f} MB)",
        flush=True,
    )

    # Optional TrajMIQ-Shared unweighted Psi(T) + metric gate weights
    psi_shared: Optional[np.ndarray] = None
    shared_w_ch: Optional[np.ndarray] = None
    if args.shared_ckpt is not None:
        sh_ckpt = torch.load(args.shared_ckpt, map_location=device, weights_only=False)
        sh_coord_only = bool(sh_ckpt.get("coord_only", eff_coord_only))
        sh_store = (
            store
            if sh_coord_only == eff_coord_only
            else prepare_or_load_dataset_cache(
                dataset=args.dataset,
                data_root=Path(args.data_dir),
                train_end=eff_train_end,
                max_len=args.max_len,
                n_subset=None if (args.dataset.lower() == "porto_1m" and max_db >= 1000000) else max_db,
                coord_only=sh_coord_only,
            )[2]
        )
        sh_model = TrajMIQModel(
            d_model=int(sh_ckpt.get("d_model", 256)),
            d_set=int(sh_ckpt.get("d_set", 128)),
            n_layers=int(sh_ckpt.get("n_layers", 4)),
            n_heads=int(sh_ckpt.get("n_heads", 4)),
            d_ff=int(sh_ckpt.get("d_ff", 768)),
            embed_dim=int(sh_ckpt.get("embed_dim", args.embed_dim)),
            r_clip=normalizer.r_clip,
            l0_scale=normalizer.l0_scale,
            l_arc0_scale=normalizer.l_arc0_scale,
            t0_scale=normalizer.t0_scale,
            v0_scale=normalizer.v0_scale,
            erp_gap_iso=(float(normalizer.erp_gap_iso[0]), float(normalizer.erp_gap_iso[1])),
            coord_only=sh_coord_only,
            use_stiefel_qr=bool(sh_ckpt.get("use_stiefel_qr", True)),
            use_gauss_lobatto=bool(sh_ckpt.get("use_gauss_lobatto", True)),
            zero_dyadic_blocks=bool(sh_ckpt.get("zero_dyadic_blocks", False)),
            zero_mass_blocks=bool(sh_ckpt.get("zero_mass_blocks", False)),
            posthoc_dense_ablation=bool(sh_ckpt.get("posthoc_dense_ablation", False)),
            disable_measure_gates=bool(sh_ckpt.get("disable_measure_gates", False)),
            sphere_l2_ablation=bool(sh_ckpt.get("sphere_l2_ablation", False)),
            v3_mode=bool(sh_ckpt.get("v3_mode", False)),
        ).to(device)
        sh_model.load_state_dict(sh_ckpt["model_state_dict"], strict=True)
        sh_model.eval()
        psi_shared, _ = encode_trips(
            sh_model, sh_store, device=device, metric=args.metric, batch_size=512, return_unweighted_psi=True
        )
        shared_w_ch = sh_model.gates.get_effective_channel_weights(args.metric).detach().cpu().numpy()

    flat_xy = np.ascontiguousarray(corpus.flat_xyt[:, :2], dtype=np.float64)
    offsets = np.ascontiguousarray(corpus.offsets, dtype=np.int64)
    gx, gy = float(normalizer.erp_gap[0]), float(normalizer.erp_gap[1])
    m_id = METRIC_NAME_TO_ID[args.metric]

    # Warm up Numba kernels once before timing
    _ = compute_query_to_db(
        flat_xy, offsets, np.array([0], dtype=np.int64), np.arange(min(16, N_total), dtype=np.int64), m_id, gx, gy
    )
    _ = _rerank_candidates_single_query(
        0, np.arange(min(8, N_total), dtype=np.int64), 5, m_id, gx, gy, flat_xy, offsets
    )

    valid_db_sizes = [int(n) for n in args.db_sizes if int(n) <= N_total]
    assert len(valid_db_sizes) > 0, f"No db_sizes {args.db_sizes} fit within corpus N_total={N_total}!"
    eff_max_db = max(valid_db_sizes)

    # Measure online batch=1 single-query compaction + neural encoding latency
    q_enc_sample = min(100, args.n_queries)
    q_enc_lats_ms = np.empty(q_enc_sample, dtype=np.float64)
    _ = encode_trips(
        model,
        CompactedTrajectoryStore.build_from_trajs([corpus.get_traj(N_total - 1)], normalizer, max_len=args.max_len, coord_only=not args.full_kinematics),
        device=device,
        metric=args.metric,
        batch_size=1,
    )
    for qi_s in range(q_enc_sample):
        t_eq0 = time.perf_counter()
        one_store = CompactedTrajectoryStore.build_from_trajs(
            [corpus.get_traj(N_total - args.n_queries + qi_s)],
            normalizer,
            max_len=args.max_len,
            coord_only=not args.full_kinematics,
        )
        _ = encode_trips(model, one_store, device=device, metric=args.metric, batch_size=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        q_enc_lats_ms[qi_s] = (time.perf_counter() - t_eq0) * 1000.0

    # Strictly held-out tail queries [N_total - Q, N_total), disjoint from [0, eff_train_end)!
    q_start = N_total - args.n_queries
    assert q_start >= eff_train_end, f"Query split [{q_start}, {N_total}) overlaps train_end={eff_train_end}!"
    query_ids = np.arange(q_start, q_start + args.n_queries, dtype=np.int64)
    Q = len(query_ids)

    gt_cache_path = (
        Path(args.data_dir)
        / args.dataset
        / f"gt_exact_q{q_start}_Q{Q}_N{eff_max_db}_tr{eff_train_end}_{normalizer.preproc_hash[:8]}_{args.metric}.npy"
    )
    if gt_cache_path.exists():
        gt_full = np.load(gt_cache_path)
    else:
        print(f"[FAISS-1M] Computing exact {Q} x {eff_max_db} GT {args.metric} distances via Numba...", flush=True)
        gt_full = compute_query_to_db(
            flat_xy, offsets, query_ids, np.arange(eff_max_db, dtype=np.int64), m_id, gx, gy
        )
        np.save(gt_cache_path, gt_full)

    raw_bytes_per_traj = float(offsets[-1] * 16 + len(offsets) * 8) / float(N_total)
    z_f32 = np.ascontiguousarray(z_all, dtype=np.float32)
    q_vec = np.ascontiguousarray(z_f32[query_ids], dtype=np.float32)
    M_pq = 16
    d_sub = args.embed_dim // M_pq

    scaling_results: Dict[str, Any] = {}

    for n_db in valid_db_sizes:
        print(f"\n--- Benchmarking Database Scale N_db = {n_db:,} ({args.metric}) ---", flush=True)
        db_vecs = np.ascontiguousarray(z_f32[:n_db], dtype=np.float32)
        n_train_idx = min(n_db, eff_train_end, max(6000, min(50000, n_db // 2)))
        train_mask = np.ones(n_train_idx, dtype=bool)
        train_mask[query_ids[query_ids < n_train_idx]] = False
        train_vecs = np.ascontiguousarray(db_vecs[:n_train_idx][train_mask], dtype=np.float32)

        gt_sub = gt_full[:, :n_db].astype(np.float64, copy=True)
        for qi_pos, q_gid in enumerate(query_ids):
            if q_gid < n_db:
                gt_sub[qi_pos, q_gid] = np.inf
        k_gt = min(50, n_db - 1)
        gt_top50 = np.zeros((Q, k_gt), dtype=np.int64)
        gt_10th_dist = np.zeros(Q, dtype=np.float64)
        all_ids_n = np.arange(n_db, dtype=np.int64)
        for i in range(Q):
            # Deterministic smallest-ID tie-breaking in float64
            order_i = np.lexsort((all_ids_n, gt_sub[i]))
            gt_top50[i] = order_i[:k_gt]
            gt_10th_dist[i] = gt_sub[i, order_i[min(9, k_gt - 1)]]

        db_entry: Dict[str, Any] = {
            "n_db": int(n_db),
            "raw_csr_mib": float(n_db * raw_bytes_per_traj / (1024.0 ** 2)),
            "flat_l2_mib": float(n_db * args.embed_dim * 4 / (1024.0 ** 2)),
            "pq16_mib": float(n_db * 16 / (1024.0 ** 2)),
            "methods": {},
        }

        # 1. Exact Brute-Force Numba DP (matched T=1 single-thread AND T=16 parallel!)
        prev_nb_t = nb.get_num_threads()
        eff_t16 = max(1, min(16, nb.config.NUMBA_NUM_THREADS))
        try:
            nb.set_num_threads(eff_t16)
            q_time_bf = min(Q, 20 if n_db >= 500000 else 50)
            t0 = time.perf_counter()
            _ = compute_query_to_db(
                flat_xy, offsets, query_ids[:q_time_bf], np.arange(n_db, dtype=np.int64), m_id, gx, gy
            )
            bf_parallel_ms = (time.perf_counter() - t0) * 1000.0 / float(q_time_bf)

            nb.set_num_threads(1)
            q_time_bf_t1 = min(Q, 5 if n_db >= 500000 else (10 if n_db >= 100000 else 25))
            t0_t1 = time.perf_counter()
            _ = compute_query_to_db(
                flat_xy, offsets, query_ids[:q_time_bf_t1], np.arange(n_db, dtype=np.int64), m_id, gx, gy
            )
            bf_t1_ms = (time.perf_counter() - t0_t1) * 1000.0 / float(q_time_bf_t1)
        finally:
            nb.set_num_threads(prev_nb_t)

        db_entry["methods"]["Exact_DP_Parallel"] = {
            "mean_ms": float(bf_parallel_ms),
            "qps": float(1000.0 / max(bf_parallel_ms, 1e-6)),
            "n_threads": int(eff_t16),
            "HR@10": 1.0,
            "index_mib": db_entry["raw_csr_mib"],
        }
        db_entry["methods"]["Exact_DP_T1"] = {
            "t1_mean_ms": float(bf_t1_ms),
            "t1_qps": float(1000.0 / max(bf_t1_ms, 1e-6)),
            "n_threads": 1,
            "n_queries_timed": int(q_time_bf_t1),
            "HR@10": 1.0,
            "index_mib": db_entry["raw_csr_mib"],
        }

        # 2. Packed STR-Tree Admissible Branch-and-Bound (`PackedSTRTreeIndex`, cold T=1 & T=16)
        # Pass full `flat_xy` and `offsets` while setting `n_db=n_db` so the STR-tree indexes
        # strictly `[0, n_db)` (`index_ram_mb()` uses `offsets[n_db]`), while held-out external
        # queries `qid >= n_db` remain addressable inside `benchmark_queries`!
        t_b0 = time.perf_counter()
        str_idx = PackedSTRTreeIndex(
            flat_xy=flat_xy,
            offsets=offsets,
            n_db=n_db,
            metric=args.metric,
            gx=gx,
            gy=gy,
            train_end=min(eff_train_end, n_db),
            fanout=16,
        )
        build_str_sec = time.perf_counter() - t_b0
        # Warm-up 1 query
        q0_id = int(query_ids[0])
        _ = str_idx.query_single(
            flat_xy[offsets[q0_id] : offsets[q0_id + 1]],
            k_top=10,
            exclude_id=q0_id if q0_id < n_db else -1,
        )

        q_time_bnb = min(Q, 100)
        bnb_lats = np.empty(q_time_bnb, dtype=np.float64)
        bnb_dp_total = 0
        bnb_hits10 = 0
        bnb_exact_dist_ok = 0
        n_denom_per_q = (n_db - 1) if int(query_ids[0]) < n_db else n_db
        for qi in range(q_time_bnb):
            qid = int(query_ids[qi])
            q_xy = flat_xy[offsets[qid] : offsets[qid + 1]]
            t_q0 = time.perf_counter()
            top10_ids, dp_c = str_idx.query_single(
                q_xy, k_top=10, exclude_id=qid if qid < n_db else -1
            )
            bnb_lats[qi] = (time.perf_counter() - t_q0) * 1000.0
            bnb_dp_total += int(dp_c)
            bnb_hits10 += len(set(top10_ids[:10].tolist()).intersection(set(gt_top50[qi, :10].tolist())))
            max_bnb_d = float(np.max(gt_sub[qi, top10_ids[: min(10, len(top10_ids))]]))
            if max_bnb_d <= gt_10th_dist[qi] * (1.0 + 1e-6) + 1e-7:
                bnb_exact_dist_ok += 1
        pruned_frac = 1.0 - (bnb_dp_total / float(max(1, q_time_bnb * n_denom_per_q)))
        cold_bench = str_idx.benchmark_queries(
            query_ids[:q_time_bnb], k_top=10, gt_top_k=gt_top50[:q_time_bnb, :10], n_threads_batch=eff_t16
        )
        cold_t16_ms = 1000.0 / max(float(cold_bench["batch_qps"]), 1e-6)
        db_entry["methods"]["Packed_STRTree_ExactBnB"] = {
            "t1_mean_ms": float(np.mean(bnb_lats)),
            "t1_p50_ms": float(np.percentile(bnb_lats, 50)),
            "t1_p90_ms": float(np.percentile(bnb_lats, 90)),
            "t1_p95_ms": float(np.percentile(bnb_lats, 95)),
            "t1_p99_ms": float(np.percentile(bnb_lats, 99)),
            "t16_mean_ms": float(cold_t16_ms),
            "batch_qps_t16": float(cold_bench["batch_qps"]),
            "speedup_t1_vs_dp_t1": float(bf_t1_ms / max(float(np.mean(bnb_lats)), 1e-6)),
            "speedup_t16_vs_dp_t16": float(bf_parallel_ms / max(cold_t16_ms, 1e-6)),
            "pruned_fraction": float(pruned_frac),
            "HR@10": float(bnb_hits10 / max(1.0, 10.0 * q_time_bnb)),
            "exact_10th_dist_match_rate": float(bnb_exact_dist_ok / max(1, q_time_bnb)),
            "n_queries_timed": int(q_time_bnb),
            "build_sec": float(build_str_sec),
            "index_mib": float(str_idx.index_ram_mb()),
        }

        # 3. FAISS IndexFlatL2
        t_b0 = time.perf_counter()
        idx_flat = faiss.IndexFlatL2(args.embed_dim)
        idx_flat.add(db_vecs)
        build_flat_s = time.perf_counter() - t_b0
        nn_flat, lat_flat = _measure_faiss_latencies(
            lambda x: idx_flat.search(x, 55)[1], lambda x: idx_flat.search(x, 55)[1], q_vec
        )
        p50_flat = _strip_self_and_take50(nn_flat, query_ids)
        db_entry["methods"]["FAISS_FlatL2"] = {
            **_compute_recall_metrics(p50_flat, gt_top50),
            **lat_flat,
            "build_sec": float(build_flat_s),
            "index_mib": db_entry["flat_l2_mb"] if "flat_l2_mb" in db_entry else db_entry["flat_l2_mib"],
        }

        # 4. FAISS IndexHNSWFlat (M=32) + Filter-and-Refine
        t_b0 = time.perf_counter()
        idx_hnsw = faiss.IndexHNSWFlat(args.embed_dim, 32)
        idx_hnsw.hnsw.efConstruction = 128
        idx_hnsw.add(db_vecs)
        build_hnsw_s = time.perf_counter() - t_b0
        hnsw_mib = db_entry["flat_l2_mib"] + float(n_db * 32 * 2 * 4 / (1024.0 ** 2))

        for ef in (32, 64, 128, 256):
            idx_hnsw.hnsw.efSearch = ef
            nn_h, lat_h = _measure_faiss_latencies(
                lambda x: idx_hnsw.search(x, 55)[1], lambda x: idx_hnsw.search(x, 55)[1], q_vec
            )
            p50_h = _strip_self_and_take50(nn_h, query_ids)
            db_entry["methods"][f"FAISS_HNSW32_ef{ef}"] = {
                **_compute_recall_metrics(p50_h, gt_top50),
                **lat_h,
                "build_sec": float(build_hnsw_s),
                "index_mib": hnsw_mib,
            }

        idx_hnsw.hnsw.efSearch = 256
        prev_t = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            for c_rerank in (50, 100, 250):
                k_fetch = min(n_db, c_rerank + 1)
                rr_lats = np.empty(Q, dtype=np.float64)
                rr_rows = np.full((Q, 50), -1, dtype=np.int64)
                for i in range(Q):
                    qid = int(query_ids[i])
                    t_s0 = time.perf_counter()
                    _, cand_row = idx_hnsw.search(q_vec[i : i + 1], k_fetch)
                    top_rr = _rerank_candidates_single_query(
                        qid, cand_row[0].astype(np.int64), min(50, c_rerank), m_id, gx, gy, flat_xy, offsets
                    )
                    rr_lats[i] = (time.perf_counter() - t_s0) * 1000.0
                    rr_rows[i, : len(top_rr)] = top_rr
                db_entry["methods"][f"TrajMIQ_HNSW32_RefineC{c_rerank}"] = {
                    **_compute_recall_metrics(rr_rows, gt_top50),
                    "t1_mean_ms": float(np.mean(rr_lats)),
                    "t1_p50_ms": float(np.percentile(rr_lats, 50)),
                    "t1_p95_ms": float(np.percentile(rr_lats, 95)),
                    "t1_p99_ms": float(np.percentile(rr_lats, 99)),
                    "index_mib": hnsw_mib + db_entry["raw_csr_mib"],
                }
        finally:
            faiss.omp_set_num_threads(prev_t)

        # 5. FAISS IndexPQ(D=128, M=16, nbits=8) -> 16 B/traj = 15.26 MiB @ 1M!
        t_b0 = time.perf_counter()
        idx_pq = _make_quiet_pq(faiss, args.embed_dim, M_pq, 8)
        idx_pq.train(train_vecs)
        idx_pq.add(db_vecs)
        build_pq_s = time.perf_counter() - t_b0
        nn_pq, lat_pq = _measure_faiss_latencies(
            lambda x: idx_pq.search(x, 55)[1], lambda x: idx_pq.search(x, 55)[1], q_vec
        )
        p50_pq = _strip_self_and_take50(nn_pq, query_ids)
        codes_q = idx_pq.sa_encode(q_vec)
        recon_q = idx_pq.sa_decode(codes_q)
        pq_mse_native = float(np.mean(np.sum((q_vec - recon_q) ** 2, axis=1)))
        db_entry["methods"]["FAISS_PQ16"] = {
            **_compute_recall_metrics(p50_pq, gt_top50),
            **lat_pq,
            "build_sec": float(build_pq_s),
            "index_mib": db_entry["pq16_mib"],
            "recon_mse": pq_mse_native,
        }

        # 5b. TrajMIQ PQ16 Warm-Started Admissible Exact BnB (`Packed_STRTree_WarmBnB_PQ16`)
        # Seeds upper bound `tau_10` from 16-byte `FAISS_PQ16` top-20 candidates, guaranteeing
        # exact HR@10 == 1.0000 while reporting honest end-to-end (PQ16 + BnB) T=1 and T=16 latency!
        warm_cands = np.ascontiguousarray(p50_pq[:q_time_bnb, :20], dtype=np.int64)
        warm_bench = str_idx.benchmark_queries(
            query_ids[:q_time_bnb],
            k_top=10,
            gt_top_k=gt_top50[:q_time_bnb, :10],
            n_threads_batch=eff_t16,
            init_cands_batch=warm_cands,
        )
        warm_t1_total_ms = float(warm_bench["mean_ms"]) + float(lat_pq["t1_mean_ms"])
        warm_t16_bnb_ms = 1000.0 / max(float(warm_bench["batch_qps"]), 1e-6)
        warm_t16_pq_ms = 1000.0 / max(float(lat_pq["batch_qps_t16"]), 1e-6)
        warm_t16_total_ms = warm_t16_bnb_ms + warm_t16_pq_ms
        db_entry["methods"]["Packed_STRTree_WarmBnB_PQ16"] = {
            "t1_mean_ms": float(warm_t1_total_ms),
            "t1_bnb_only_ms": float(warm_bench["mean_ms"]),
            "t1_p50_ms": float(warm_bench["p50_ms"]) + float(lat_pq["t1_p50_ms"]),
            "t1_p95_ms": float(warm_bench["p95_ms"]) + float(lat_pq["t1_p95_ms"]),
            "t1_p99_ms": float(warm_bench["p99_ms"]) + float(lat_pq["t1_p99_ms"]),
            "t16_mean_ms": float(warm_t16_total_ms),
            "batch_qps_t16": float(1000.0 / max(warm_t16_total_ms, 1e-6)),
            "speedup_t1_vs_dp_t1": float(bf_t1_ms / max(warm_t1_total_ms, 1e-6)),
            "speedup_t16_vs_dp_t16": float(bf_parallel_ms / max(warm_t16_total_ms, 1e-6)),
            "pruned_fraction": float(warm_bench["pruned_fraction"]),
            "HR@10": float(warm_bench["HR@10"]),
            "n_queries_timed": int(q_time_bnb),
            "build_sec": float(build_str_sec + build_pq_s),
            "index_mib": float(str_idx.index_ram_mb() + db_entry["pq16_mib"]),
        }

        prev_t_pq = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            for c_rerank in (50, 100, 250):
                k_fetch = min(n_db, c_rerank + 1)
                pq_rr_lats = np.empty(Q, dtype=np.float64)
                pq_rr_rows = np.full((Q, 50), -1, dtype=np.int64)
                for i in range(Q):
                    qid = int(query_ids[i])
                    t_s0 = time.perf_counter()
                    _, cand_row = idx_pq.search(q_vec[i : i + 1], k_fetch)
                    top_rr = _rerank_candidates_single_query(
                        qid, cand_row[0].astype(np.int64), min(50, c_rerank), m_id, gx, gy, flat_xy, offsets
                    )
                    pq_rr_lats[i] = (time.perf_counter() - t_s0) * 1000.0
                    pq_rr_rows[i, : len(top_rr)] = top_rr
                db_entry["methods"][f"TrajMIQ_PQ16_RefineC{c_rerank}"] = {
                    **_compute_recall_metrics(pq_rr_rows, gt_top50),
                    "t1_mean_ms": float(np.mean(pq_rr_lats)),
                    "t1_p50_ms": float(np.percentile(pq_rr_lats, 50)),
                    "t1_p95_ms": float(np.percentile(pq_rr_lats, 95)),
                    "t1_p99_ms": float(np.percentile(pq_rr_lats, 99)),
                    "index_mib": db_entry["pq16_mib"],
                    "index_plus_csr_mib": db_entry["pq16_mib"] + db_entry["raw_csr_mib"],
                }
        finally:
            faiss.omp_set_num_threads(prev_t_pq)

        # 6. FAISS IndexIVFPQ + Filter-and-Refine
        nlist = min(1024, max(16, min(max(64, int(np.sqrt(n_db))), len(train_vecs) // 16)))
        if len(train_vecs) >= nlist * 16:
            t_b0 = time.perf_counter()
            quantizer = faiss.IndexFlatL2(args.embed_dim)
            idx_ivfpq = faiss.IndexIVFPQ(quantizer, args.embed_dim, nlist, M_pq, 8)
            idx_ivfpq.cp.min_points_per_centroid = 1
            idx_ivfpq.cp.verbose = False
            idx_ivfpq.pq.cp.min_points_per_centroid = 1
            idx_ivfpq.pq.cp.verbose = False
            idx_ivfpq.train(train_vecs)
            idx_ivfpq.add(db_vecs)
            build_ivfpq_s = time.perf_counter() - t_b0
            ivfpq_mib = float(n_db * (16 + 8) / (1024.0 ** 2))

            for nprobe in (16, 32, 64):
                if nprobe > nlist:
                    continue
                idx_ivfpq.nprobe = nprobe
                nn_ivf, lat_ivf = _measure_faiss_latencies(
                    lambda x: idx_ivfpq.search(x, 55)[1], lambda x: idx_ivfpq.search(x, 55)[1], q_vec
                )
                p50_ivf = _strip_self_and_take50(nn_ivf, query_ids)
                db_entry["methods"][f"FAISS_IVFPQ16_np{nprobe}"] = {
                    **_compute_recall_metrics(p50_ivf, gt_top50),
                    **lat_ivf,
                    "build_sec": float(build_ivfpq_s),
                    "index_mib": ivfpq_mib,
                }

        # 7. Optional TrajMIQ-Shared 1-Index 4-Metric Weighted-ADC PQ16 (15.26 MiB @ 1M for ALL 4 metrics!)
        if psi_shared is not None and shared_w_ch is not None:
            sh_dim = int(psi_shared.shape[1])
            sh_d_sub = sh_dim // M_pq
            psi_db = np.ascontiguousarray(psi_shared[:n_db], dtype=np.float32)
            psi_tr = np.ascontiguousarray(psi_db[:n_train_idx][train_mask], dtype=np.float32)
            psi_q = np.ascontiguousarray(psi_shared[query_ids], dtype=np.float32)

            idx_sh_pq = _make_quiet_pq(faiss, sh_dim, M_pq, 8)
            idx_sh_pq.train(psi_tr)
            codes_sh_db = np.ascontiguousarray(idx_sh_pq.sa_encode(psi_db), dtype=np.uint8)
            cb = faiss.vector_to_array(idx_sh_pq.pq.centroids).reshape(M_pq, 256, sh_d_sub)
            w2 = np.asarray(shared_w_ch, dtype=np.float32).reshape(M_pq, 1, sh_d_sub) ** 2

            # Warm-up single-query Numba Weighted-ADC
            q0_lut = np.ascontiguousarray(
                np.sum(w2 * ((psi_q[0].reshape(M_pq, 1, sh_d_sub) - cb) ** 2), axis=-1)[None, :, :],
                dtype=np.float32,
            )
            n_warm_sh = min(64, n_db)
            _ = _weighted_adc_topk_numba(codes_sh_db[:n_warm_sh], q0_lut, query_ids[:1], max(1, min(50, n_warm_sh - 1)))

            sh_lats = np.empty(Q, dtype=np.float64)
            sh_top50 = np.full((Q, 50), -1, dtype=np.int64)
            prev_nt = nb.get_num_threads()
            nb.set_num_threads(1)
            try:
                for i in range(Q):
                    t_w0 = time.perf_counter()
                    q_blocks = psi_q[i].reshape(M_pq, 1, sh_d_sub)
                    lut_i = np.ascontiguousarray(
                        np.sum(w2 * ((q_blocks - cb) ** 2), axis=-1)[None, :, :],
                        dtype=np.float32,
                    )
                    top_i = _weighted_adc_topk_numba(codes_sh_db, lut_i, query_ids[i : i + 1], min(50, n_db - 1))
                    sh_lats[i] = (time.perf_counter() - t_w0) * 1000.0
                    sh_top50[i, : top_i.shape[1]] = top_i[0]
            finally:
                nb.set_num_threads(prev_nt)

            db_entry["methods"]["TrajMIQ_Shared_WeightedADC_PQ16"] = {
                **_compute_recall_metrics(sh_top50, gt_top50),
                "t1_mean_ms": float(np.mean(sh_lats)),
                "t1_p50_ms": float(np.percentile(sh_lats, 50)),
                "t1_p95_ms": float(np.percentile(sh_lats, 95)),
                "index_mib_all4_shared": db_entry["pq16_mib"],
            }

            prev_nt2 = nb.get_num_threads()
            nb.set_num_threads(1)
            try:
                for c_rerank in (50, 100, 250):
                    k_cand = min(c_rerank, n_db - 1)
                    sh_rr_lats = np.empty(Q, dtype=np.float64)
                    sh_rr_rows = np.full((Q, 50), -1, dtype=np.int64)
                    for i in range(Q):
                        qid = int(query_ids[i])
                        t_w0 = time.perf_counter()
                        q_blocks = psi_q[i].reshape(M_pq, 1, sh_d_sub)
                        lut_i = np.ascontiguousarray(
                            np.sum(w2 * ((q_blocks - cb) ** 2), axis=-1)[None, :, :],
                            dtype=np.float32,
                        )
                        cand_i = _weighted_adc_topk_numba(codes_sh_db, lut_i, query_ids[i : i + 1], k_cand)
                        top_rr = _rerank_candidates_single_query(
                            qid, cand_i[0].astype(np.int64), min(50, k_cand), m_id, gx, gy, flat_xy, offsets
                        )
                        sh_rr_lats[i] = (time.perf_counter() - t_w0) * 1000.0
                        sh_rr_rows[i, : len(top_rr)] = top_rr
                    db_entry["methods"][f"TrajMIQ_Shared_WeightedADC_RefineC{c_rerank}"] = {
                        **_compute_recall_metrics(sh_rr_rows, gt_top50),
                        "t1_mean_ms": float(np.mean(sh_rr_lats)),
                        "t1_p50_ms": float(np.percentile(sh_rr_lats, 50)),
                        "t1_p95_ms": float(np.percentile(sh_rr_lats, 95)),
                        "t1_p99_ms": float(np.percentile(sh_rr_lats, 99)),
                        "index_mib_all4_shared": db_entry["pq16_mib"],
                        "index_plus_csr_mib": db_entry["pq16_mib"] + db_entry["raw_csr_mib"],
                    }
            finally:
                nb.set_num_threads(prev_nt2)

        # 8. Controlled 4-Arm Theorem 3 Quantization Experiment on largest DB size
        if n_db == eff_max_db:
            rng_q = np.random.default_rng(2027)
            q_mat, r_mat = np.linalg.qr(rng_q.standard_normal((args.embed_dim, args.embed_dim)))
            d_sgn = np.sign(np.diag(r_mat))
            d_sgn[d_sgn == 0] = 1.0
            q_mat = (q_mat * d_sgn).astype(np.float32)

            arms_out: Dict[str, Any] = {}
            for arm_name, x_db, x_tr, x_q, use_opq in [
                ("Aligned_PQ16", db_vecs, train_vecs, q_vec, False),
                ("Rotated_PQ16", np.ascontiguousarray(db_vecs @ q_mat), np.ascontiguousarray(train_vecs @ q_mat), np.ascontiguousarray(q_vec @ q_mat), False),
                ("Aligned_OPQ16", db_vecs, train_vecs, q_vec, True),
                ("Rotated_OPQ16", np.ascontiguousarray(db_vecs @ q_mat), np.ascontiguousarray(train_vecs @ q_mat), np.ascontiguousarray(q_vec @ q_mat), True),
            ]:
                if use_opq:
                    idx_arm: faiss.Index = _make_quiet_opq(faiss, args.embed_dim, M_pq, 8)
                else:
                    idx_arm = _make_quiet_pq(faiss, args.embed_dim, M_pq, 8)
                idx_arm.train(x_tr)
                idx_arm.add(x_db)
                _, nn_arm = idx_arm.search(x_q, 55)
                p50_arm = _strip_self_and_take50(nn_arm, query_ids)
                rec_arm = idx_arm.sa_decode(idx_arm.sa_encode(x_q))
                mse_arm = float(np.mean(np.sum((x_q - rec_arm) ** 2, axis=1)))
                arms_out[arm_name] = {
                    **_compute_recall_metrics(p50_arm, gt_top50),
                    "recon_mse": mse_arm,
                    "off_block_cov_ratio": compute_geometry_diagnostics(x_q)["pq_off_block_cov_ratio"],
                }
            db_entry["theorem3_four_arms"] = arms_out

        scaling_results[str(n_db)] = db_entry
        bnb_m = db_entry["methods"]["Packed_STRTree_ExactBnB"]
        print(
            f"[N={n_db:,}] ExactDP={bf_parallel_ms:.2f}ms | STRTree_BnB p50={bnb_m['t1_p50_ms']:.2f}ms "
            f"(pruned {bnb_m['pruned_fraction']*100:.1f}%, HR@10={bnb_m['HR@10']:.4f}) | "
            f"FlatL2 HR@10={db_entry['methods']['FAISS_FlatL2']['HR@10']:.4f} | "
            f"PQ16 HR@10={db_entry['methods']['FAISS_PQ16']['HR@10']:.4f} ({db_entry['pq16_mib']:.2f} MiB)",
            flush=True,
        )

    summary = {
        "run_id": args.run_id,
        "dataset": args.dataset,
        "metric": args.metric,
        "ckpt": args.ckpt,
        "shared_ckpt": args.shared_ckpt,
        "n_total_encoded": int(N_total),
        "encode_wall_sec": float(encode_wall_sec),
        "encode_throughput_traj_per_sec": float(N_total / max(encode_wall_sec, 1e-6)),
        "encode_peak_vram_mb": encode_vram_mb,
        "single_query_encode_p50_ms": float(np.percentile(q_enc_lats_ms, 50)),
        "single_query_encode_p95_ms": float(np.percentile(q_enc_lats_ms, 95)),
        "single_query_encode_mean_ms": float(np.mean(q_enc_lats_ms)),
        "n_queries": int(Q),
        "query_range": [int(q_start), int(q_start + Q)],
        "scaling": scaling_results,
    }
    with open(res_dir / "faiss_1m_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    scaling_compat_dir = Path(args.results_root).parent / "scaling" / args.run_id
    scaling_compat_dir.mkdir(parents=True, exist_ok=True)
    with open(scaling_compat_dir / f"scaling_{args.metric}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[FAISS-1M] Saved complete results to {res_dir / 'faiss_1m_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
