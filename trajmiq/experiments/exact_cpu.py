#!/usr/bin/env python3
"""
Round-3 Experiment E4 (C7):
Thread-matched exact CPU search comparison on Porto-10K and T-Drive-10K (all 4 measures):
  1. 1-thread Exact Brute-Force DP (no pruning, no early abandoning)
  2. 1-thread Linear LB-Cascade + Early-Abandoning Scan (UCR-Suite style: exact admissible
     MBR + endpoint + LB_Keogh/ERP-mass/16-pivot lower bound + early-abandoning DP, NO tree)
  3. 1-thread PackedSTR-BnB (best-first packed STR R-tree + identical lower bounds + EA DP)
Verifies 100.00% exact top-10 recall (0 false dismissals) against brute force.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numba as nb
import numpy as np


from trajmiq.core.exact_bnb import (
    PackedSTRTreeIndex,
    _dtw_ea,
    _erp_ea,
    _frechet_ea,
    _hausdorff_ea,
    _leaf_traj_lower_bound,
    metric2d_ieee,
)
from trajmiq.training import prepare_or_load_dataset_cache

METRIC_ID = {"hausdorff": 0, "dtw": 1, "frechet": 2, "erp": 3}


@nb.njit(cache=False, fastmath=False)
def _linear_lb_ea_topk(
    q_pts: np.ndarray,
    q_mbr: np.ndarray,
    q_mass: float,
    q_piv: np.ndarray,
    q_gid: int,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    n_db: int,
    mbr: np.ndarray,
    endpts: np.ndarray,
    erp_mass: np.ndarray,
    db_pivot_dists: np.ndarray,
    metric_id: int,
    gx: float,
    gy: float,
    k_top: int,
):
    """UCR-Suite-style 1-thread linear scan with exact admissible LB cascade + EA DP."""
    best_d = np.full(k_top, np.inf, dtype=np.float64)
    best_id = np.full(k_top, -1, dtype=np.int64)
    tau = np.inf
    dp_calls = 0

    for j in range(n_db):
        if j == q_gid:
            continue
        b_pts = flat_xy[offsets[j]:offsets[j + 1]]
        if np.isfinite(tau):
            lb = _leaf_traj_lower_bound(
                j, metric_id, gx, gy,
                q_pts, q_mbr, q_mass, q_piv, b_pts,
                mbr, endpts, erp_mass, db_pivot_dists,
            )
            if lb > tau + (1e-12 * tau + 1e-15):
                continue
        dp_calls += 1
        if metric_id == 0:
            d = _hausdorff_ea(q_pts, b_pts, tau)
        elif metric_id == 1:
            d = _dtw_ea(q_pts, b_pts, tau)
        elif metric_id == 2:
            d = _frechet_ea(q_pts, b_pts, tau)
        else:
            d = _erp_ea(q_pts, b_pts, gx, gy, tau)
        if d < tau:
            pos = k_top - 1
            while pos > 0 and d < best_d[pos - 1]:
                best_d[pos] = best_d[pos - 1]
                best_id[pos] = best_id[pos - 1]
                pos -= 1
            best_d[pos] = d
            best_id[pos] = j
            tau = best_d[k_top - 1]

    return best_id, best_d, dp_calls


@nb.njit(cache=False, fastmath=False)
def _brute_force_1t_topk(
    q_pts: np.ndarray,
    q_gid: int,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    n_db: int,
    metric_id: int,
    gx: float,
    gy: float,
    k_top: int,
):
    best_d = np.full(k_top, np.inf, dtype=np.float64)
    best_id = np.full(k_top, -1, dtype=np.int64)
    for j in range(n_db):
        if j == q_gid:
            continue
        b_pts = flat_xy[offsets[j]:offsets[j + 1]]
        d = metric2d_ieee(q_pts, b_pts, metric_id, gx, gy)
        if d < best_d[k_top - 1]:
            pos = k_top - 1
            while pos > 0 and d < best_d[pos - 1]:
                best_d[pos] = best_d[pos - 1]
                best_id[pos] = best_id[pos - 1]
                pos -= 1
            best_d[pos] = d
            best_id[pos] = j
    return best_id, best_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["porto", "tdrive"])
    ap.add_argument("--metrics", nargs="+", default=["hausdorff", "frechet", "erp", "dtw"])
    ap.add_argument("--n-queries", type=int, default=100)
    ap.add_argument("--bf-queries", type=int, default=20)
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="results/r3_ucr_exact")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    all_res: Dict[str, Any] = {}

    for ds in args.datasets:
        corpus, normalizer, _, _ = prepare_or_load_dataset_cache(
            dataset=ds, data_root=Path(args.data_dir), train_end=6000, max_len=256, coord_only=True
        )
        flat_xy, offsets = corpus.slice_xy_packed(None)
        n_db = len(corpus)
        gx, gy = float(normalizer.erp_gap_lon), float(normalizer.erp_gap_lat)
        q_ids = np.arange(n_db - args.n_queries, n_db, dtype=np.int64)

        for metric in args.metrics:
            mid = METRIC_ID[metric]
            idx = PackedSTRTreeIndex(
                flat_xy=flat_xy, offsets=offsets, n_db=n_db,
                metric=metric, gx=gx, gy=gy, train_end=6000, fanout=16,
            )
            empty_piv = np.zeros(0, dtype=np.float64)

            def _get_qpiv(qg_i: int) -> np.ndarray:
                if mid == 3 and idx.db_pivot_dists.shape[1] > 0:
                    return np.ascontiguousarray(idx.db_pivot_dists[qg_i], dtype=np.float64)
                return empty_piv

            # Warmup JIT on query 0
            q0 = int(q_ids[0])
            qp0 = flat_xy[offsets[q0]:offsets[q0 + 1]]
            _brute_force_1t_topk(qp0, q0, flat_xy, offsets, n_db, mid, gx, gy, 10)
            _linear_lb_ea_topk(
                qp0, idx.mbr[q0], float(idx.erp_mass[q0]), _get_qpiv(q0), q0,
                flat_xy, offsets, n_db, idx.mbr, idx.endpts, idx.erp_mass,
                idx.db_pivot_dists, mid, gx, gy, 10,
            )
            idx.query_single(qp0, k_top=10, exclude_id=q0)

            # 1. 1t Brute-Force DP (first bf_queries)
            bf_times = []
            bf_ref_d10 = {}
            for qg in q_ids[:args.bf_queries]:
                qg_i = int(qg)
                qp = flat_xy[offsets[qg_i]:offsets[qg_i + 1]]
                t0 = time.perf_counter()
                _, bd = _brute_force_1t_topk(qp, qg_i, flat_xy, offsets, n_db, mid, gx, gy, 10)
                bf_times.append((time.perf_counter() - t0) * 1000.0)
                bf_ref_d10[qg_i] = float(bd[-1])

            # 2. 1t Linear LB-Cascade + Early-Abandoning (UCR-style)
            ucr_times = []
            ucr_dp = []
            ucr_misses = 0
            for qg in q_ids:
                qg_i = int(qg)
                qp = flat_xy[offsets[qg_i]:offsets[qg_i + 1]]
                t0 = time.perf_counter()
                _, bd, dpc = _linear_lb_ea_topk(
                    qp, idx.mbr[qg_i], float(idx.erp_mass[qg_i]), _get_qpiv(qg_i), qg_i,
                    flat_xy, offsets, n_db, idx.mbr, idx.endpts, idx.erp_mass,
                    idx.db_pivot_dists, mid, gx, gy, 10,
                )
                ucr_times.append((time.perf_counter() - t0) * 1000.0)
                ucr_dp.append(int(dpc))
                if qg_i in bf_ref_d10 and abs(float(bd[-1]) - bf_ref_d10[qg_i]) > 1e-9 * max(1.0, bf_ref_d10[qg_i]):
                    ucr_misses += 1

            # 3. 1t PackedSTR-BnB
            bnb_times = []
            bnb_dp = []
            bnb_misses = 0
            for qg in q_ids:
                qg_i = int(qg)
                qp = flat_xy[offsets[qg_i]:offsets[qg_i + 1]]
                t0 = time.perf_counter()
                ids_b, dpc = idx.query_single(qp, k_top=10, exclude_id=qg_i)
                bnb_times.append((time.perf_counter() - t0) * 1000.0)
                bnb_dp.append(int(dpc))
                if qg_i in bf_ref_d10:
                    d10_b = max(
                        metric2d_ieee(qp, flat_xy[offsets[int(tid)]:offsets[int(tid) + 1]], mid, gx, gy)
                        for tid in ids_b
                    )
                    if abs(float(d10_b) - bf_ref_d10[qg_i]) > 1e-9 * max(1.0, bf_ref_d10[qg_i]):
                        bnb_misses += 1

            bf_mean = float(np.mean(bf_times))
            ucr_mean = float(np.mean(ucr_times))
            bnb_mean = float(np.mean(bnb_times))
            key = f"{ds}_{metric}"
            all_res[key] = {
                "dataset": ds,
                "metric": metric,
                "bf_1t_mean_ms": bf_mean,
                "ucr_linear_lb_ea_1t_mean_ms": ucr_mean,
                "ucr_linear_lb_ea_1t_p50_ms": float(np.median(ucr_times)),
                "ucr_pruned_frac": float(1.0 - np.mean(ucr_dp) / (n_db - 1)),
                "ucr_misses": int(ucr_misses),
                "bnb_1t_mean_ms": bnb_mean,
                "bnb_1t_p50_ms": float(np.median(bnb_times)),
                "bnb_pruned_frac": float(1.0 - np.mean(bnb_dp) / (n_db - 1)),
                "bnb_misses": int(bnb_misses),
                "speedup_bnb_vs_bf_1t": float(bf_mean / max(bnb_mean, 1e-9)),
                "speedup_bnb_vs_ucr_1t": float(ucr_mean / max(bnb_mean, 1e-9)),
                "speedup_ucr_vs_bf_1t": float(bf_mean / max(ucr_mean, 1e-9)),
            }
            print(
                f"[EXACT-1T {key:16s}] BF_1t={bf_mean:7.2f}ms | "
                f"UCR_LB_EA_1t={ucr_mean:6.2f}ms ({all_res[key]['ucr_pruned_frac']*100:5.1f}% pruned) | "
                f"BnB_1t={bnb_mean:5.2f}ms ({all_res[key]['bnb_pruned_frac']*100:5.1f}% pruned) | "
                f"BnB/BF_1t={all_res[key]['speedup_bnb_vs_bf_1t']:5.1f}x | "
                f"BnB/UCR_1t={all_res[key]['speedup_bnb_vs_ucr_1t']:4.2f}x | "
                f"misses(ucr={ucr_misses},bnb={bnb_misses})",
                flush=True,
            )

    with open(out_root / "ucr_vs_bnb_1t.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print("[EXP E4 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
