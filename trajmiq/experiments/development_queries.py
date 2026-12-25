#!/usr/bin/env python3
"""Generate exact binary64 top-10 ground truth for 1,000 Porto-1M test queries
[999000, 1000000) (800 fresh prospective IDs [999000, 999800) + legacy 200
[999800, 1000000)) via PackedSTR-BnB, verify 100% agreement on legacy 200,
and evaluate all frozen 16B methods (Q16, RQ2-16B, 4xOPQ4, L16_12+4_clamped,
L16_8+4+MVVO) with paired 10,000-draw 95% bootstrap CIs (Review 2 C2 & Area Chair P0).

From the repository root: python3 -m trajmiq.experiments.development_queries --out results/trajmiq_r7/confirm1000.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import faiss
import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.budget_latency import Packed, SharedScan, lookup_select
from trajmiq.experiments.landmark_labels import ids as split_ids
from trajmiq.experiments.landmarks_four_measures import (
    build_weight_grid, compute_gap_moments, erp_exact_val_top10, fit_1d_lloyd,
    quantize_1d, score_components_batch, select_top250,
)
from trajmiq.experiments.request_bundle import fit_pq1, scan_mvvo_topc, scan_rq2_topc
from trajmiq.experiments.refine_1m import load_gt
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.exact_bnb import PackedSTRTreeIndex

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")
Q_START, Q_END = 999000, 1000000  # 1000 queries: [999000,999800) fresh 800 + [999800,1000000) legacy 200
BOOT = 10_000


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 2021):
    """a, b: (Q,) per-query percent scores; returns [mean_diff, lo95, hi95]."""
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    xy_all, offsets = corpus.slice_xy_packed()
    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    qids = np.arange(Q_START, Q_END, dtype=np.int64)

    # Step 1: Compute exact binary64 top-10 for all 1,000 queries via PackedSTRTreeIndex!
    gt_dir = Path("results/trajmiq_r7/gt1000")
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt1000 = {}
    for m in METRICS4:
        cache_f = gt_dir / f"top10_{m}.npy"
        if cache_f.is_file():
            top10 = np.load(cache_f, allow_pickle=False)
        else:
            t_b = time.time()
            idx = PackedSTRTreeIndex(xy_all, offsets, 1_000_000, m, gx, gy, train_end=50_000, fanout=16)
            print(f"  Built PackedSTR ({m}) in {time.time()-t_b:.1f}s; solving 1,000 exact top-10...", flush=True)
            t_q = time.time()
            top10, _, _ = idx.query_batch_exact(qids, k_top=10, n_threads=32)
            print(f"    Solved 1,000 exact {m} queries in {time.time()-t_q:.1f}s", flush=True)
            np.save(cache_f, top10)
        # Verify 100% agreement on legacy 200 [999800, 1000000) against archived exact GT!
        legacy = load_gt(Path(f"data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy"))
        mismatches = int(np.sum([set(top10[800 + i].tolist()) != set(legacy[i].tolist()) for i in range(200)]))
        exact_ord = int(np.sum([np.array_equal(top10[800 + i], legacy[i]) for i in range(200)]))
        print(f"  Verified {m:10s} legacy-200 vs PackedSTR-1000: set_mismatches={mismatches}/200, exact_order={exact_ord}/200", flush=True)
        gt1000[m] = top10

    # Step 2: Load frozen 16B models & fit training-only indices
    model, psi, _ = req.load_model("shared", norm)
    with torch.no_grad():
        gates = {m: model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRICS4}
    shared = SharedScan(gates["dtw"], psi, np.ones(128, dtype=np.float32))
    q_codes, q_books = shared.codes, shared.centers

    # RQ2-16B
    c_b67, bk_b67 = fit_pq1(psi[:50000, 48:64], psi[:, 48:64], 2021)
    c_b1213, bk_b1213 = fit_pq1(psi[:50000, 96:112], psi[:, 96:112], 2021)
    c14_2, bk14_2 = fit_pq1((psi[:, 112:120] - q_books[14][q_codes[:, 14]])[:50000], psi[:, 112:120] - q_books[14][q_codes[:, 14]], 2021)
    c15_2, bk15_2 = fit_pq1((psi[:, 120:128] - q_books[15][q_codes[:, 15]])[:50000], psi[:, 120:128] - q_books[15][q_codes[:, 15]], 2021)
    rq_codes12 = np.ascontiguousarray(np.column_stack([q_codes[:, 0:6], c_b67[:, None], q_codes[:, 8:12], c_b1213[:, None]]), dtype=np.uint8)
    c14_1 = np.ascontiguousarray(q_codes[:, 14], dtype=np.uint8)
    c15_1 = np.ascontiguousarray(q_codes[:, 15], dtype=np.uint8)
    rq_dot14, rq_dot15 = {}, {}
    for m in METRICS4:
        g14 = gates[m][112:120].astype(np.float32); g15 = gates[m][120:128].astype(np.float32)
        rq_dot14[m] = np.ascontiguousarray(2.0 * ((q_books[14] * g14[None, :]) @ (bk14_2 * g14[None, :]).T), dtype=np.float32)
        rq_dot15[m] = np.ascontiguousarray(2.0 * ((q_books[15] * g15[None, :]) @ (bk15_2 * g15[None, :]).T), dtype=np.float32)

    # 4x OPQ4
    opq4_idx = {m: Packed(psi * gates[m], np.flatnonzero(gates[m] > 0), True) for m in METRICS4}

    # L16_8_4_MVVO (validation-selected weights strictly on val_ids vs [0, 999000) — zero overlap with fresh 800!)
    fit = json.loads(Path("results/trajmiq_r5/landmark_fit/fit.json").read_text())
    piv8 = np.asarray(fit["candidates"][fit["source"]]["pivots"][:8], dtype=np.float32)
    lb16 = np.asarray(fit["books"], dtype=np.float32)
    lm_codes16 = np.load("results/trajmiq_r5/landmark_fit/codes.npy", allow_pickle=False)
    moments = compute_gap_moments(xy_all, offsets, gx, gy)
    m_books = [
        fit_1d_lloyd(moments[:50000, 0], symmetric=False),
        fit_1d_lloyd(moments[:50000, 2], symmetric=False),
        fit_1d_lloyd(moments[:50000, 3], symmetric=False),
        fit_1d_lloyd(moments[:50000, 4], symmetric=True),
    ]
    mvvo_codes = np.ascontiguousarray(np.column_stack([
        lm_codes16[:, :8], lm_codes16[:, 12:16],
        quantize_1d(moments[:, 0], m_books[0])[:, None],
        quantize_1d(moments[:, 2], m_books[1])[:, None],
        quantize_1d(moments[:, 3], m_books[2])[:, None],
        quantize_1d(moments[:, 4], m_books[3])[:, None],
    ]), dtype=np.uint8)
    piv_gap_d = np.sqrt((piv8[:, 0].astype(np.float64) - gx) ** 2 + (piv8[:, 1].astype(np.float64) - gy) ** 2).astype(np.float32)
    piv_book8 = lb16[:8]
    piv_book8_c = np.minimum(piv_book8, piv_gap_d[:, None])
    ep_book4 = lb16[12:16].astype(np.float64)
    ext_books4 = [b.astype(np.float64) for b in m_books]

    # Select MVVO shortlist weights strictly on val_ids vs [0, 999000) (completely disjoint from all 1,000 test IDs!)
    val_ids = split_ids()[1].astype(np.int64)
    val_gt = {}
    for m in METRICS4:
        if m == "erp":
            val_gt[m] = erp_exact_val_top10(xy_all, offsets, val_ids, Q_START, gx, gy)
        else:
            idx_v = PackedSTRTreeIndex(xy_all, offsets, Q_START, m, gx, gy, train_end=50_000, fanout=16)
            val_gt[m], _, _ = idx_v.query_batch_exact(val_ids, k_top=10, n_threads=32)
    mvvo_w = {}
    for mid, m in enumerate(METRICS4):
        samp = [[] for _ in range(8)]
        for vi in range(32):
            q = int(val_ids[vi])
            x12 = lm.encode_query(corpus.get_traj(q), piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[q]
            dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            comp = score_components_batch(mvvo_codes, dl_r, dl_c, de, dx, mid, Q_START)
            for ci in range(8):
                med = float(np.median(comp[ci]))
                if med > 1e-12: samp[ci].append(med)
        scales = np.array([float(np.median(s)) if s else 1.0 for s in samp], dtype=np.float64)
        grid = build_weight_grid(mid, 4, scales)
        hits = np.zeros((len(grid), 2), dtype=np.int64)
        for vi in range(len(val_ids)):
            q = int(val_ids[vi])
            x12 = lm.encode_query(corpus.get_traj(q), piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[q]
            dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            comp = score_components_batch(mvvo_codes, dl_r, dl_c, de, dx, mid, Q_START)
            tset = set(val_gt[m][vi].tolist())
            for gi, w in enumerate(grid):
                ids = select_top250(comp, q, w)
                hits[gi, 0] += len(tset & set(ids[:10].tolist()))
                hits[gi, 1] += len(tset & set(ids.tolist()))
        best_i = int(max(range(len(grid)), key=lambda i: (hits[i, 1], hits[i, 0], -i)))
        mvvo_w[m] = grid[best_i]

    # Step 3: Evaluate ALL 4 frozen methods across ALL 1,000 queries (C=250 + OPQ4 C=875)!
    print("Evaluating all frozen 16B methods across 1,000 Porto-1M queries...", flush=True)
    arms = ["trajmiq_q16_C250", "trajmiq_rq2_C250", "opq4_C250", "opq4_C875", "mvvo16_C250"]
    scores = {a: {m: np.empty(1000, dtype=np.float64) for m in METRICS4} for a in arms}
    r10_scores = {a: {m: np.empty(1000, dtype=np.float64) for m in METRICS4} for a in ("trajmiq_q16_C250", "trajmiq_rq2_C250", "mvvo16_C250")}

    for mid, m in enumerate(METRICS4):
        gt = gt1000[m]
        g = gates[m].reshape(16, 8).astype(np.float32)
        # 1) TrajMIQ Q16 (batched lookup_select over 1000 queries!)
        q_vecs = psi[qids].reshape(1000, 16, 1, 8)
        luts = np.sum((g[None, :, None, :] * (q_vecs - q_books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        top_q16 = lookup_select(q_codes, luts, Q_START, 250)
        for i in range(1000):
            tset = set(gt[i].tolist())
            scores["trajmiq_q16_C250"][m][i] = len(tset & set(top_q16[i].tolist())) * 10.0
            r10_scores["trajmiq_q16_C250"][m][i] = len(tset & set(top_q16[i, :10].tolist())) * 10.0

        # 2) OPQ4 C=250 & C=875
        db_o = opq4_idx[m]
        luts_o = np.stack([db_o.lookup(psi[q] * gates[m])[0] for q in qids], axis=0)
        top_o = lookup_select(db_o.codes, luts_o, Q_START, 875)
        for i in range(1000):
            tset = set(gt[i].tolist())
            scores["opq4_C250"][m][i] = len(tset & set(top_o[i, :250].tolist())) * 10.0
            scores["opq4_C875"][m][i] = len(tset & set(top_o[i, :875].tolist())) * 10.0

        # 3) TrajMIQ-RQ2-16B & MVVO-16B (exact per-query scan)
        g14 = g[14]; use14 = bool(np.max(np.abs(g14)) >= 1e-8)
        g15 = g[15]; use15 = bool(np.max(np.abs(g15)) >= 1e-8)
        g67 = np.concatenate([g[6], g[7]]); g1213 = np.concatenate([g[12], g[13]])
        c14_1w = q_books[14] * g14[None, :]; c14_2w = bk14_2 * g14[None, :]
        c15_1w = q_books[15] * g15[None, :]; c15_2w = bk15_2 * g15[None, :]
        n14_2 = np.sum(c14_2w * c14_2w, axis=-1); n15_2 = np.sum(c15_2w * c15_2w, axis=-1)
        for i, q in enumerate(qids):
            qi = int(q)
            z = psi[qi]
            luts12 = np.empty((12, 256), dtype=np.float32)
            for b in range(6):
                gb = g[b]
                luts12[b] = 0.0 if np.max(np.abs(gb)) < 1e-8 else np.sum((gb * (z[b * 8:(b + 1) * 8][None, :] - q_books[b])) ** 2, axis=-1)
            luts12[6] = 0.0 if np.max(np.abs(g67)) < 1e-8 else np.sum((g67 * (z[48:64][None, :] - bk_b67)) ** 2, axis=-1)
            for idx_j, b in enumerate((8, 9, 10, 11)):
                gb = g[b]
                luts12[7 + idx_j] = 0.0 if np.max(np.abs(gb)) < 1e-8 else np.sum((gb * (z[b * 8:(b + 1) * 8][None, :] - q_books[b])) ** 2, axis=-1)
            luts12[11] = 0.0 if np.max(np.abs(g1213)) < 1e-8 else np.sum((g1213 * (z[96:112][None, :] - bk_b1213)) ** 2, axis=-1)
            if use14:
                zq14 = z[112:120] * g14
                lut14_1 = np.sum((zq14[None, :] - c14_1w) ** 2, axis=-1, dtype=np.float32)
                lut14_2 = (n14_2 - 2.0 * (c14_2w @ zq14)).astype(np.float32)
            else:
                lut14_1 = np.zeros(256, dtype=np.float32); lut14_2 = np.zeros(256, dtype=np.float32)
            if use15:
                zq15 = z[120:128] * g15
                lut15_1 = np.sum((zq15[None, :] - c15_1w) ** 2, axis=-1, dtype=np.float32)
                lut15_2 = (n15_2 - 2.0 * (c15_2w @ zq15)).astype(np.float32)
            else:
                lut15_1 = np.zeros(256, dtype=np.float32); lut15_2 = np.zeros(256, dtype=np.float32)
            top_rq = scan_rq2_topc(rq_codes12, luts12, c14_1, c14_2, lut14_1, lut14_2, rq_dot14[m],
                                   c15_1, c15_2, lut15_1, lut15_2, rq_dot15[m], use14, use15, qi, 250)
            tset = set(gt[i].tolist())
            scores["trajmiq_rq2_C250"][m][i] = len(tset & set(top_rq.tolist())) * 10.0
            r10_scores["trajmiq_rq2_C250"][m][i] = len(tset & set(top_rq[:10].tolist())) * 10.0

            # MVVO-16B
            x12 = lm.encode_query(corpus.get_traj(qi), piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[qi]
            dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            top_mv = scan_mvvo_topc(mvvo_codes, dl_r, dl_c, de, dx, mvvo_w[m], mid, qi, 250)
            scores["mvvo16_C250"][m][i] = len(tset & set(top_mv.tolist())) * 10.0
            r10_scores["mvvo16_C250"][m][i] = len(tset & set(top_mv[:10].tolist())) * 10.0
        print(f"  Completed 1,000-query eval for {m}", flush=True)

    # Summarize across three slices: fresh_800 [0:800], legacy_200 [800:1000], all_1000 [0:1000]
    summary = {}
    for sname, sl in (("fresh_800", slice(0, 800)), ("legacy_200", slice(800, 1000)), ("all_1000", slice(0, 1000))):
        sub = {}
        for a in arms:
            m4 = np.mean([scores[a][m][sl] for m in METRICS4], axis=0)
            m3 = np.mean([scores[a][m][sl] for m in METRICS4[:3]], axis=0)
            sub[a] = {
                "macro4": round(float(m4.mean()), 2),
                "macro3": round(float(m3.mean()), 2),
                "by_metric": {m: round(float(scores[a][m][sl].mean()), 2) for m in METRICS4},
            }
        # Paired 95% CIs on key comparisons!
        def macro4_vec(a): return np.mean([scores[a][m][sl] for m in METRICS4], axis=0)
        sub["paired_ci95"] = {
            "trajmiq_q16_minus_opq4_C250_4M": paired_ci(macro4_vec("trajmiq_q16_C250"), macro4_vec("opq4_C250")),
            "trajmiq_rq2_minus_trajmiq_q16_4M": paired_ci(macro4_vec("trajmiq_rq2_C250"), macro4_vec("trajmiq_q16_C250")),
            "trajmiq_rq2_minus_trajmiq_q16_ERP": paired_ci(scores["trajmiq_rq2_C250"]["erp"][sl], scores["trajmiq_q16_C250"]["erp"][sl]),
            "trajmiq_rq2_minus_opq4_C875_4M": paired_ci(macro4_vec("trajmiq_rq2_C250"), macro4_vec("opq4_C875")),
            "mvvo16_minus_trajmiq_rq2_4M": paired_ci(macro4_vec("mvvo16_C250"), macro4_vec("trajmiq_rq2_C250")),
            "mvvo16_minus_trajmiq_q16_4M": paired_ci(macro4_vec("mvvo16_C250"), macro4_vec("trajmiq_q16_C250")),
        }
        summary[sname] = sub
        print(f"\n=== SLICE: {sname} ===", flush=True)
        for a in arms:
            v = sub[a]
            print(f"  {a:18s}: 4M={v['macro4']:5.2f}% (3M={v['macro3']:5.2f}%; H={v['by_metric']['hausdorff']:5.2f} D={v['by_metric']['dtw']:5.2f} F={v['by_metric']['frechet']:5.2f} E={v['by_metric']['erp']:5.2f})", flush=True)
        for k, ci in sub["paired_ci95"].items():
            print(f"  CI {k:34s}: {ci[0]:+.2f} pp [{ci[1]:+.2f}, {ci[2]:+.2f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "wall_sec": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"\n1000-QUERY CONFIRMATION COMPLETE in {round(time.time()-t0, 1)}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
