#!/usr/bin/env python3
"""CPU-only R7 diagnostics:
  1. Fixed-permutation physical PQ co-design control + K=128/256 sensitivity (10K v3).
  2. Porto-1M causal block-by-block quantization audit (B0..B15 rescue & damage),
     uncompressed vs scalar L16 decomposition, nested PQ train-size sensitivity,
     and fixed-16B zero-retraining B14 recoding tests.
  3. Length-stratified recall audit across all four collections.

From the repository root: python3 -m trajmiq.experiments.quantization_diagnostics --out results/trajmiq_r7/diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import faiss
import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.refine_1m import SharedScan, load_gt
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.eval import _make_quiet_pq

# v3_mode=True semantic groups:
# Even intensive: B0,B1,B2,B3,B4,B5,B6,B7,B8,B10 (10 blocks = 80 dims)
# Odd intensive:  B9,B11,B12,B13,B15 (5 blocks = 40 dims)
# Mass extensive: B14 (1 block = 8 dims)
EVEN_BLOCKS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)
ODD_BLOCKS = (9, 11, 12, 13, 15)
MASS_BLOCKS = (14,)
EVEN_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in EVEN_BLOCKS])
ODD_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in ODD_BLOCKS])
MASS_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in MASS_BLOCKS])
INTENSIVE_DIMS = np.concatenate([EVEN_DIMS, ODD_DIMS])


def fit_pq_custom(x_train: np.ndarray, x_all: np.ndarray, m: int, nbits: int, seed: int):
    pq = _make_quiet_pq(faiss, x_train.shape[1], m, nbits)
    pq.pq.cp.seed = int(seed)
    pq.train(np.ascontiguousarray(x_train, dtype=np.float32))
    k = 1 << nbits
    dsub = x_train.shape[1] // m
    books = faiss.vector_to_array(pq.pq.centroids).reshape(m, k, dsub).copy()
    n = len(x_all)
    codes = np.empty((n, m), dtype=np.uint8)
    if nbits == 8:
        for lo in range(0, n, 32768):
            codes[lo:lo + 32768] = pq.sa_encode(np.ascontiguousarray(x_all[lo:lo + 32768], dtype=np.float32))
    else:
        # Seven-bit PQ packs 16 assignments in 14 bytes. Unpack for lookup only.
        if nbits != 7 or m != 16:
            raise ValueError('Expected 16 seven-bit subquantizers')
        packed = pq.sa_encode(np.ascontiguousarray(x_all, dtype=np.float32))
        bits = np.unpackbits(packed, axis=1, bitorder='little').reshape(n,m,nbits)
        codes[:] = np.packbits(bits, axis=2, bitorder='little')[:, :, 0]
        if not np.array_equal(books[np.arange(m),codes].reshape(n,-1), pq.sa_decode(packed)):
            raise ValueError('Unpacking changed the decoded vectors')
    return codes, books


def eval_pq_10k(psi: np.ndarray, weights: dict, truth: dict, perm: np.ndarray,
                nbits: int = 8, seed: int = 2021, check_haus_rev: bool = False):
    xp = np.ascontiguousarray(psi[:, perm], dtype=np.float32)
    if sorted(perm.tolist()) != list(range(128)):
        raise ValueError('Not a coordinate permutation')
    if check_haus_rev:
        # Use the same assignment routine on both orientations. Never fit on a reversed copy.
        rev = xp.copy()
        rev[:, np.isin(perm, ODD_DIMS)] *= -1
        both, books = fit_pq_custom(xp[:6000], np.vstack((xp,rev)), 16, nbits, seed)
        codes, codes_rev = np.split(both, 2)
    else:
        codes, books = fit_pq_custom(xp[:6000], xp, 16, nbits, seed)
    qids = np.arange(7000, 10000, dtype=np.int64)
    out = {}
    for m in METRIC_NAMES:
        w = weights[m][perm].astype(np.float32)
        w16 = w.reshape(16, 1, 8)
        q = xp[qids].reshape(len(qids), 16, 1, 8)
        # LUT: (Q, 16, K)
        luts = np.sum((w16 * (q - books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        top = eq.lookup_select(codes, luts, int(qids[0]), 250)
        gt = truth[m]
        hits10 = hits50 = hits250 = 0
        for i in range(len(qids)):
            tset = set(gt[i].tolist())
            row = top[i].tolist()
            hits10 += len(tset & set(row[:10]))
            hits50 += len(tset & set(row[:50]))
            hits250 += len(tset & set(row[:250]))
        out[m] = {
            "r10": hits10 / (10.0 * len(qids)) * 100.0,
            "c50": hits50 / (10.0 * len(qids)) * 100.0,
            "c250": hits250 / (10.0 * len(qids)) * 100.0,
        }
    out["macro_r10"] = float(np.mean([out[m]["r10"] for m in METRIC_NAMES]))
    out["macro_c50"] = float(np.mean([out[m]["c50"] for m in METRIC_NAMES]))
    out["macro_c250"] = float(np.mean([out[m]["c250"] for m in METRIC_NAMES]))

    if check_haus_rev:
        # Negate odd coordinates of stored features, not raw trajectories.
        w = weights["hausdorff"][perm].astype(np.float32)
        w16 = w.reshape(16, 1, 8)
        # Evaluate Hausdorff LUT score change on first 200 test queries against all 10K gallery rows
        qsub = xp[7000:7200].reshape(200, 16, 1, 8)
        luts = np.sum((w16 * (qsub - books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        changed_codes = float(np.mean(codes != codes_rev))
        # Exact score difference for Hausdorff on all 200 x 10000 pairs
        s0 = np.zeros((200, 10000), dtype=np.float32)
        s1 = np.zeros((200, 10000), dtype=np.float32)
        for b in range(16):
            s0 += luts[:, b, codes[:, b]]
            s1 += luts[:, b, codes_rev[:, b]]
        diff = np.abs(s0 - s1)
        # Top-10 rank flip rate on Hausdorff
        if np.array_equal(np.sort(perm[ODD_DIMS]), ODD_DIMS) and diff.max() != 0:
            raise ValueError('Parity-preserving layout changed a Hausdorff score')
        s0[np.arange(200),qids[:200]] = np.inf
        s1[np.arange(200),qids[:200]] = np.inf
        t0 = np.argsort(s0, axis=1, kind='stable')[:, :10]
        t1 = np.argsort(s1, axis=1, kind='stable')[:, :10]
        flip = float(np.mean([len(set(t0[i]) ^ set(t1[i])) > 0 for i in range(200)]))
        out["haus_odd_negation"] = {
            "max_abs_score_diff": float(diff.max()),
            "mean_abs_score_diff": float(diff.mean()),
            "frac_nonzero_pairs": float(np.mean(diff > 1e-6)),
            "top10_any_flip_rate": flip,
            "code_change_rate": changed_codes,
        }
    return out


def part1_permutation_and_k_sensitivity():
    print("\n=== PART 1: FIXED-PERMUTATION CO-DESIGN CONTROL & K=128/256 SENSITIVITY ===", flush=True)
    res = {}
    for ds in ("geolife", "tdrive", "porto"):
        psi, weights, info = eq.load_joint(ds, 2021)
        truth = {}
        for m in METRIC_NAMES:
            gt = eq.load_gt_distance_matrix(ds, m, Path("data"))
            truth[m] = eq.true_neighbors(gt, 7000, 10000)
            del gt

        native_perm = np.arange(128, dtype=np.int64)
        nat = eval_pq_10k(psi, weights, truth, native_perm, nbits=8, seed=2021, check_haus_rev=True)

        groups = {"within_parity": [], "cross_parity_b14fixed": [], "full_random": []}
        for s in (101, 102, 103, 104, 105):
            rng = np.random.default_rng(s)
            # within_parity: permute inside even (80), odd (40), mass (8), place back in original block slots
            p_wp = np.empty(128, dtype=np.int64)
            p_wp[EVEN_DIMS] = rng.permutation(EVEN_DIMS)
            p_wp[ODD_DIMS] = rng.permutation(ODD_DIMS)
            p_wp[MASS_DIMS] = rng.permutation(MASS_DIMS)
            groups["within_parity"].append(eval_pq_10k(psi, weights, truth, p_wp, nbits=8, seed=2021, check_haus_rev=(s == 101)))

            p_cp = np.empty(128, dtype=np.int64)
            p_cp[INTENSIVE_DIMS] = rng.permutation(INTENSIVE_DIMS)
            p_cp[MASS_DIMS] = MASS_DIMS
            groups["cross_parity_b14fixed"].append(eval_pq_10k(psi, weights, truth, p_cp, nbits=8, seed=2021, check_haus_rev=(s == 101)))

            p_fr = rng.permutation(128)
            groups["full_random"].append(eval_pq_10k(psi, weights, truth, p_fr, nbits=8, seed=2021, check_haus_rev=(s == 101)))

        # Vary the clustering seed for one separate fixed full permutation (fresh RNG).
        rng0 = np.random.default_rng(101)
        p_fr0 = rng0.permutation(128)
        ksens = {}
        for nbits in (7, 8):
            nat_k = [eval_pq_10k(psi, weights, truth, native_perm, nbits=nbits, seed=2021 + i) for i in range(5)]
            rnd_k = [eval_pq_10k(psi, weights, truth, p_fr0, nbits=nbits, seed=2021 + i) for i in range(5)]
            ksens[f"K{1<<nbits}"] = {
                "native_macro_r10_mean": float(np.mean([x["macro_r10"] for x in nat_k])),
                "native_macro_r10_std": float(np.std([x["macro_r10"] for x in nat_k])),
                "random_macro_r10_mean": float(np.mean([x["macro_r10"] for x in rnd_k])),
                "gap_r10_per_seed": [round(nat_k[i]["macro_r10"] - rnd_k[i]["macro_r10"], 3) for i in range(5)],
                "native_macro_c250_mean": float(np.mean([x["macro_c250"] for x in nat_k])),
                "random_macro_c250_mean": float(np.mean([x["macro_c250"] for x in rnd_k])),
            }

        summary = {
            "native": nat,
            "means": {
                k: {
                    "macro_r10": float(np.mean([x["macro_r10"] for x in v])),
                    "macro_c50": float(np.mean([x["macro_c50"] for x in v])),
                    "macro_c250": float(np.mean([x["macro_c250"] for x in v])),
                    "per_metric_r10": {m: float(np.mean([x[m]["r10"] for x in v])) for m in METRIC_NAMES},
                    "per_metric_c250": {m: float(np.mean([x[m]["c250"] for x in v])) for m in METRIC_NAMES},
                    "haus_odd_negation": v[0]["haus_odd_negation"],
                }
                for k, v in groups.items()
            },
            "k_sensitivity": ksens,
        }
        res[ds] = summary
        print(f"  {ds:8s} native={nat['macro_r10']:.2f}% (C250={nat['macro_c250']:.2f}%) | "
              f"within_parity={summary['means']['within_parity']['macro_r10']:.2f}% (rev_flip={summary['means']['within_parity']['haus_odd_negation']['top10_any_flip_rate']:.3f}) | "
              f"cross_parity={summary['means']['cross_parity_b14fixed']['macro_r10']:.2f}% (rev_flip={summary['means']['cross_parity_b14fixed']['haus_odd_negation']['top10_any_flip_rate']:.3f}) | "
              f"full_random={summary['means']['full_random']['macro_r10']:.2f}% (rev_flip={summary['means']['full_random']['haus_odd_negation']['top10_any_flip_rate']:.3f})",
              flush=True)
        print(f"    K128 gap={ksens['K128']['native_macro_r10_mean']-ksens['K128']['random_macro_r10_mean']:+.2f} pp | "
              f"K256 gap={ksens['K256']['native_macro_r10_mean']-ksens['K256']['random_macro_r10_mean']:+.2f} pp", flush=True)
    return res


def score_dists_1m(dists: np.ndarray, test_ids: np.ndarray, gt: np.ndarray):
    hits10 = hits50 = hits250 = 0
    for i, q in enumerate(test_ids):
        row = dists[i]
        row[q] = np.inf
        top = np.argpartition(row, 250)[:250]
        top = top[np.argsort(row[top])]
        tset = set(gt[i].tolist())
        hits10 += len(tset & set(top[:10].tolist()))
        hits50 += len(tset & set(top[:50].tolist()))
        hits250 += len(tset & set(top[:250].tolist()))
    q = len(test_ids)
    return {"r10": hits10 / (10.0 * q) * 100.0, "c50": hits50 / (10.0 * q) * 100.0, "c250": hits250 / (10.0 * q) * 100.0}


def part2_porto1m_causal_audit():
    print("\n=== PART 2: PORTO-1M CAUSAL B0..B15 AUDIT, UNCOMPRESSED L16, FIXED-16B B14 FIXES, & TRAIN-SIZE SENSITIVITY ===", flush=True)
    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    model, psi, meta = req.load_model("shared", norm)
    test_ids = np.arange(999800, 1000000, dtype=np.int64)

    with torch.no_grad():
        gates = {m: model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRIC_NAMES}
    gts = {m: load_gt(Path(f"data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy")) for m in METRIC_NAMES}

    # Base PQ16 (reproduces SharedScan exactly)
    shared = SharedScan(gates["dtw"], psi, np.ones(128, dtype=np.float32))
    codes = shared.codes
    books = shared.centers  # (16, 256, 8)

    # Precompute per-block FP32 and PQ squared distances for each measure: shape (16, 200, 1M) is 12.8 GB too big,
    # so compute total FP32 and total PQ per measure, then swap 1 block at a time (only 200 x 1M x 4B = 800 MB!).
    block_audit = {}
    for m in METRIC_NAMES:
        g = gates[m].reshape(16, 8)
        # Total FP32 and total PQ distances: (200, 1M) float32
        d_fp = np.zeros((200, 1_000_000), dtype=np.float32)
        d_pq = np.zeros((200, 1_000_000), dtype=np.float32)
        block_fp = []
        block_pq = []
        for b in range(16):
            gb = g[b]
            if float(np.max(np.abs(gb))) < 1e-8:
                block_fp.append(None)
                block_pq.append(None)
                continue
            xb = psi[:, b * 8:(b + 1) * 8] * gb[None, :]
            qb = xb[test_ids]
            # FP32 block squared dist: (200, 1M)
            n2 = np.sum(xb * xb, axis=1)
            q2 = np.sum(qb * qb, axis=1)
            dfb = np.maximum(n2[None, :] + q2[:, None] - 2.0 * (qb @ xb.T), 0.0).astype(np.float32)
            # PQ block squared dist via LUT: (200, 256)
            cb = books[b] * gb[None, :]
            lut = np.sum((qb[:, None, :] - cb[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            dpb = lut[:, codes[:, b]]
            d_fp += dfb
            d_pq += dpb
            block_fp.append(dfb)
            block_pq.append(dpb)

        fp_res = score_dists_1m(d_fp.copy(), test_ids, gts[m])
        pq_res = score_dists_1m(d_pq.copy(), test_ids, gts[m])
        rescue = {}
        damage = {}
        for b in range(16):
            if block_fp[b] is None:
                continue
            # All PQ except block b restored to FP32
            r_mat = d_pq - block_pq[b] + block_fp[b]
            rescue[f"B{b}"] = score_dists_1m(r_mat, test_ids, gts[m])
            # All FP32 except block b quantized to PQ
            dmg_mat = d_fp - block_fp[b] + block_pq[b]
            damage[f"B{b}"] = score_dists_1m(dmg_mat, test_ids, gts[m])
        block_audit[m] = {"fp32": fp_res, "pq16": pq_res, "rescue_1block_fp32": rescue, "damage_1block_pq": damage}
        top_rescue = sorted(rescue.items(), key=lambda kv: kv[1]["c250"] - pq_res["c250"], reverse=True)[:3]
        top_dmg = sorted(damage.items(), key=lambda kv: fp_res["c250"] - kv[1]["c250"], reverse=True)[:3]
        print(f"  {m:10s}: FP32 C250={fp_res['c250']:.2f}% -> PQ16={pq_res['c250']:.2f}% (drop {fp_res['c250']-pq_res['c250']:+.2f} pp) | "
              f"top rescue: {[(k, round(v['c250']-pq_res['c250'], 2)) for k,v in top_rescue]} | "
              f"top damage: {[(k, round(fp_res['c250']-v['c250'], 2)) for k,v in top_dmg]}", flush=True)
        del block_fp, block_pq, d_fp, d_pq

    # --- Uncompressed FP32 L16 vs Scalar L16 on Porto-1M ---
    print("  Computing uncompressed FP32 L16 vs scalar L16 on Porto-1M...", flush=True)
    fit = json.loads(Path("results/trajmiq_r5/landmark_fit/fit.json").read_text())
    piv = np.asarray(fit["candidates"][fit["source"]]["pivots"], dtype=np.float32)
    flat_xy = np.ascontiguousarray(corpus.flat_xyt[:, :2], dtype=np.float32)
    raw_feat = lm.raw_features(flat_xy, corpus.offsets, piv)  # (1M, 16) float32: 12 pivot mins + 4 endpoints
    uncomp_l16 = {}
    # Frozen Porto-1M shortlist policies from equal_porto_1m/frozen.json: H=(0.5,0), DTW=(1,0.25), F=(0,0)
    rescore_cfg = {"hausdorff": (0.5, 0.0), "dtw": (1.0, 0.25), "frechet": (0.0, 0.0)}
    for j, m in enumerate(("hausdorff", "dtw", "frechet")):
        qfeat = raw_feat[test_ids]  # (200, 16)
        # Compute in batches of 50
        d_plain = np.empty((200, 1_000_000), dtype=np.float32)
        d_resc = np.empty((200, 1_000_000), dtype=np.float32)
        theta, beta = rescore_cfg[m]
        for s in range(0, 200, 25):
            e = min(200, s + 25)
            dp = np.abs(raw_feat[None, :, :12] - qfeat[s:e, None, :12])  # (25, 1M, 12)
            mx = np.max(dp, axis=-1)
            msq = np.mean(dp * dp, axis=-1)
            if j == 0:
                L = mx
                E2 = 0.0
            else:
                st_d = np.sqrt((raw_feat[None, :, 12] - qfeat[s:e, None, 12]) ** 2 +
                               (raw_feat[None, :, 13] - qfeat[s:e, None, 13]) ** 2)
                en_d = np.sqrt((raw_feat[None, :, 14] - qfeat[s:e, None, 14]) ** 2 +
                               (raw_feat[None, :, 15] - qfeat[s:e, None, 15]) ** 2)
                L = np.maximum(mx, np.maximum(st_d, en_d))
                E2 = ((st_d + en_d) * 0.5) ** 2 if j == 1 else np.maximum(st_d, en_d) ** 2
            d_plain[s:e] = L * L
            d_resc[s:e] = (1.0 - theta) * (L * L) + theta * (msq + beta * E2)
        uncomp_l16[m] = {
            "uncompressed_plain": score_dists_1m(d_plain, test_ids, gts[m]),
            "uncompressed_rescored": score_dists_1m(d_resc, test_ids, gts[m]),
        }
        print(f"    Uncompressed L16 {m:10s}: plain C250={uncomp_l16[m]['uncompressed_plain']['c250']:.2f}% (R10={uncomp_l16[m]['uncompressed_plain']['r10']:.2f}%) | "
              f"rescored C250={uncomp_l16[m]['uncompressed_rescored']['c250']:.2f}% (R10={uncomp_l16[m]['uncompressed_rescored']['r10']:.2f}%)", flush=True)

    # --- Fixed-16B zero-retraining B14 recoding experiments on Porto-1M ---
    print("  Testing zero-retraining fixed-16B B14 fixes on Porto-1M...", flush=True)
    # 1) asinh companding on B14 decoded back to original units
    b14 = psi[:, 14 * 8:15 * 8]
    b14_scale = np.maximum(np.median(np.abs(b14[:50000]), axis=0), 1e-4).astype(np.float32)
    b14_comp = np.arcsinh(b14 / b14_scale[None, :]).astype(np.float32)
    c_comp, bk_comp = fit_pq_custom(b14_comp[:50000], b14_comp, 1, 8, 2021)
    bk_comp_orig = (np.sinh(bk_comp[0]) * b14_scale[None, :]).astype(np.float32)  # (256, 8)

    # 2) Fixed-16B zero-retraining rate reallocation targeting the exact bottleneck blocks (B14 and B15!):
    #    - Merge B6+B7 (16D -> 1 byte) + Split B14 into 2 bytes
    #    - Merge B6+B7 (16D -> 1 byte) AND B12+B13 (16D -> 1 byte) + Split B14 (2 bytes) + Split B15 (2 bytes)!
    b67 = psi[:, 6 * 8:8 * 8]
    c_b67, bk_b67 = fit_pq_custom(b67[:50000], b67, 1, 8, 2021)
    b1213 = psi[:, 12 * 8:14 * 8]
    c_b1213, bk_b1213 = fit_pq_custom(b1213[:50000], b1213, 1, 8, 2021)

    b14_a1 = np.ascontiguousarray(b14[:, [0, 1, 2]])
    b14_a2 = np.ascontiguousarray(b14[:, [3, 4, 5, 6, 7]])
    c_a1, bk_a1 = fit_pq_custom(b14_a1[:50000], b14_a1, 1, 8, 2021)
    c_a2, bk_a2 = fit_pq_custom(b14_a2[:50000], b14_a2, 1, 8, 2021)

    b14_b1 = np.ascontiguousarray(b14[:, [2]])
    b14_b2 = np.ascontiguousarray(b14[:, [0, 1, 3, 4, 5, 6, 7]])
    c_b1, bk_b1 = fit_pq_custom(b14_b1[:50000], b14_b1, 1, 8, 2021)
    c_b2, bk_b2 = fit_pq_custom(b14_b2[:50000], b14_b2, 1, 8, 2021)

    b15 = psi[:, 15 * 8:16 * 8]
    c_b15_2, bk_b15_2 = fit_pq_custom(b15[:50000], b15, 2, 8, 2021)  # 2 x 4D bytes for B15!
    # Also try 2-stage residual quantization (RQ2) on B14 (2 bytes) and B15 (2 bytes)!
    b14_res = b14 - books[14][codes[:, 14]]
    c_b14_r2, bk_b14_r2 = fit_pq_custom(b14_res[:50000], b14_res, 1, 8, 2021)
    b15_res = b15 - books[15][codes[:, 15]]
    c_b15_r2, bk_b15_r2 = fit_pq_custom(b15_res[:50000], b15_res, 1, 8, 2021)

    recodes = {
        "asinh_compand_B14": {},
        "merge_B6B7_only_15B": {},
        "split_B14_012_vs_34567_16B": {},
        "split_B14_radial1D_vs_rest_16B": {},
        "split_B14_and_B15_PQ2_16B": {},
        "split_B14_and_B15_RQ2_16B": {},
    }
    for m in METRIC_NAMES:
        g = gates[m].reshape(16, 8)
        d_base = np.zeros((200, 1_000_000), dtype=np.float32)
        d_blk = [None] * 16
        for b in range(16):
            gb = g[b]
            if float(np.max(np.abs(gb))) < 1e-8:
                continue
            qb = psi[test_ids, b * 8:(b + 1) * 8] * gb[None, :]
            cb = books[b] * gb[None, :]
            lut = np.sum((qb[:, None, :] - cb[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            dpb = lut[:, codes[:, b]]
            d_base += dpb
            d_blk[b] = dpb

        # 1) asinh companding B14
        if d_blk[14] is not None:
            gb14 = g[14]
            qb14 = psi[test_ids, 14 * 8:15 * 8] * gb14[None, :]
            lut_c = np.sum((qb14[:, None, :] - (bk_comp_orig * gb14[None, :])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            recodes["asinh_compand_B14"][m] = score_dists_1m(d_base - d_blk[14] + lut_c[:, c_comp[:, 0]], test_ids, gts[m])
        else:
            recodes["asinh_compand_B14"][m] = block_audit[m]["pq16"]

        # Merged B6+B7 replacement
        d_m67 = d_base.copy()
        if d_blk[6] is not None or d_blk[7] is not None:
            if d_blk[6] is not None:
                d_m67 -= d_blk[6]
            if d_blk[7] is not None:
                d_m67 -= d_blk[7]
            g67 = np.concatenate([g[6], g[7]])
            q67 = psi[test_ids, 6 * 8:8 * 8] * g67[None, :]
            lut67 = np.sum((q67[:, None, :] - (bk_b67[0] * g67[None, :])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            d_m67 += lut67[:, c_b67[:, 0]]
        recodes["merge_B6B7_only_15B"][m] = score_dists_1m(d_m67.copy(), test_ids, gts[m])

        # Merged B6+B7 AND B12+B13 replacement (14 bytes -> frees 2 bytes for B14 & B15!)
        d_m2 = d_m67.copy()
        if d_blk[12] is not None or d_blk[13] is not None:
            if d_blk[12] is not None:
                d_m2 -= d_blk[12]
            if d_blk[13] is not None:
                d_m2 -= d_blk[13]
            g1213 = np.concatenate([g[12], g[13]])
            q1213 = psi[test_ids, 12 * 8:14 * 8] * g1213[None, :]
            lut1213 = np.sum((q1213[:, None, :] - (bk_b1213[0] * g1213[None, :])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            d_m2 += lut1213[:, c_b1213[:, 0]]

        # Compute split B14 & split B15 terms
        d_b14_a = d_b14_b = d_b14_rq = None
        if d_blk[14] is not None:
            gb14 = g[14]
            q_a1 = psi[test_ids, 14 * 8:14 * 8 + 3] * gb14[None, :3]
            q_a2 = psi[test_ids, 14 * 8 + 3:15 * 8] * gb14[None, 3:]
            lut_a1 = np.sum((q_a1[:, None, :] - (bk_a1[0] * gb14[None, :3])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            lut_a2 = np.sum((q_a2[:, None, :] - (bk_a2[0] * gb14[None, 3:])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            d_b14_a = lut_a1[:, c_a1[:, 0]] + lut_a2[:, c_a2[:, 0]]
            recodes["split_B14_012_vs_34567_16B"][m] = score_dists_1m(d_m67 - d_blk[14] + d_b14_a, test_ids, gts[m])

            idx_r = [0, 1, 3, 4, 5, 6, 7]
            q_b1 = psi[test_ids, 14 * 8 + 2:14 * 8 + 3] * gb14[None, 2:3]
            q_b2 = psi[np.ix_(test_ids, [14 * 8 + i for i in idx_r])] * gb14[None, idx_r]
            lut_b1 = np.sum((q_b1[:, None, :] - (bk_b1[0] * gb14[None, 2:3])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            lut_b2 = np.sum((q_b2[:, None, :] - (bk_b2[0] * gb14[None, idx_r])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            d_b14_b = lut_b1[:, c_b1[:, 0]] + lut_b2[:, c_b2[:, 0]]
            recodes["split_B14_radial1D_vs_rest_16B"][m] = score_dists_1m(d_m67 - d_blk[14] + d_b14_b, test_ids, gts[m])

            # 2-stage RQ on B14: exact ||w*(q - c1 - c2)||^2 (exact table + cross-term via 2x256 centroids!)
            x_rq14 = (books[14][codes[:, 14]] + bk_b14_r2[0][c_b14_r2[:, 0]]) * gb14[None, :]
            qb14 = psi[test_ids, 14 * 8:15 * 8] * gb14[None, :]
            n2_14 = np.sum(x_rq14 * x_rq14, axis=1)
            q2_14 = np.sum(qb14 * qb14, axis=1)
            d_b14_rq = np.maximum(n2_14[None, :] + q2_14[:, None] - 2.0 * (qb14 @ x_rq14.T), 0.0).astype(np.float32)
        else:
            recodes["split_B14_012_vs_34567_16B"][m] = recodes["merge_B6B7_only_15B"][m]
            recodes["split_B14_radial1D_vs_rest_16B"][m] = recodes["merge_B6B7_only_15B"][m]

        d_b15_pq2 = d_b15_rq = None
        if d_blk[15] is not None:
            gb15 = g[15]
            q15_0 = psi[test_ids, 15 * 8:15 * 8 + 4] * gb15[None, :4]
            q15_1 = psi[test_ids, 15 * 8 + 4:16 * 8] * gb15[None, 4:]
            l15_0 = np.sum((q15_0[:, None, :] - (bk_b15_2[0] * gb15[None, :4])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            l15_1 = np.sum((q15_1[:, None, :] - (bk_b15_2[1] * gb15[None, 4:])[None, :, :]) ** 2, axis=-1, dtype=np.float32)
            d_b15_pq2 = l15_0[:, c_b15_2[:, 0]] + l15_1[:, c_b15_2[:, 1]]

            x_rq15 = (books[15][codes[:, 15]] + bk_b15_r2[0][c_b15_r2[:, 0]]) * gb15[None, :]
            qb15 = psi[test_ids, 15 * 8:16 * 8] * gb15[None, :]
            n2_15 = np.sum(x_rq15 * x_rq15, axis=1)
            q2_15 = np.sum(qb15 * qb15, axis=1)
            d_b15_rq = np.maximum(n2_15[None, :] + q2_15[:, None] - 2.0 * (qb15 @ x_rq15.T), 0.0).astype(np.float32)

        d_pq2 = d_m2.copy()
        d_rq2 = d_m2.copy()
        if d_blk[14] is not None:
            d_pq2 = d_pq2 - d_blk[14] + d_b14_a
            d_rq2 = d_rq2 - d_blk[14] + d_b14_rq
        if d_blk[15] is not None:
            d_pq2 = d_pq2 - d_blk[15] + d_b15_pq2
            d_rq2 = d_rq2 - d_blk[15] + d_b15_rq
        recodes["split_B14_and_B15_PQ2_16B"][m] = score_dists_1m(d_pq2, test_ids, gts[m])
        recodes["split_B14_and_B15_RQ2_16B"][m] = score_dists_1m(d_rq2, test_ids, gts[m])

    for k, v in recodes.items():
        m4 = float(np.mean([v[m]["c250"] for m in METRIC_NAMES]))
        m3 = float(np.mean([v[m]["c250"] for m in ("hausdorff", "dtw", "frechet")]))
        print(f"    Recode {k:32s}: 4M={m4:.2f}% | 3M={m3:.2f}% | H={v['hausdorff']['c250']:.2f} D={v['dtw']['c250']:.2f} F={v['frechet']['c250']:.2f} E={v['erp']['c250']:.2f}", flush=True)

    # --- Nested PQ training-size sensitivity on Porto-1M (6k, 10k, 25k, 50k) ---
    print("  Testing Porto-1M PQ training-size sensitivity (6k, 10k, 25k, 50k)...", flush=True)
    train_sens = {}
    for ntr in (6000, 10000, 25000, 50000):
        c_n, bk_n = fit_pq_custom(psi[:ntr], psi, 16, 8, 2021)
        row = {}
        for m in METRIC_NAMES:
            g = gates[m].reshape(16, 8)
            d_n = np.zeros((200, 1_000_000), dtype=np.float32)
            for b in range(16):
                gb = g[b]
                if float(np.max(np.abs(gb))) < 1e-8:
                    continue
                qb = psi[test_ids, b * 8:(b + 1) * 8] * gb[None, :]
                cb = bk_n[b] * gb[None, :]
                lut = np.sum((qb[:, None, :] - cb[None, :, :]) ** 2, axis=-1, dtype=np.float32)
                d_n += lut[:, c_n[:, b]]
            row[m] = score_dists_1m(d_n, test_ids, gts[m])
        row["macro4_r10"] = float(np.mean([row[m]["r10"] for m in METRIC_NAMES]))
        row["macro4_c250"] = float(np.mean([row[m]["c250"] for m in METRIC_NAMES]))
        train_sens[str(ntr)] = row
        print(f"    N_train={ntr:5d}: 4M R10={row['macro4_r10']:.2f}% | 4M C250={row['macro4_c250']:.2f}% (ERP={row['erp']['c250']:.2f}%)", flush=True)

    return {
        "block_audit": block_audit,
        "uncompressed_l16": uncomp_l16,
        "fixed16b_b14_recodes": recodes,
        "pq_train_size_sensitivity": train_sens,
    }


def part3_length_stratification():
    print("\n=== PART 3: ZERO-RETRAINING LENGTH-STRATIFIED RECALL AUDIT (ALL 4 DATASETS) ===", flush=True)
    buckets = [(1, 64), (65, 128), (129, 256), (257, 512), (513, 100000)]
    out = {}
    for ds in ("porto", "tdrive", "geolife", "porto_1m"):
        if ds == "porto_1m":
            corpus = lm.load_raw_dataset(Path("data/porto_1m"))
            norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
            model, psi, _ = req.load_model("shared", norm)
            with torch.no_grad():
                weights = {m: model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRIC_NAMES}
            shared = SharedScan(weights["dtw"], psi, np.ones(128, dtype=np.float32))
            codes, books = shared.codes, shared.centers
            qids = np.arange(999800, 1000000, dtype=np.int64)
            truth = {m: load_gt(Path(f"data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy")) for m in METRIC_NAMES}
        else:
            corpus = lm.load_raw_dataset(Path("data"), ds)
            psi, weights, _ = eq.load_joint(ds, 2021)
            codes, books = eq.fit_pq(psi, 16, 2021)
            qids = np.arange(7000, 10000, dtype=np.int64)
            truth = {}
            for m in METRIC_NAMES:
                gt = eq.load_gt_distance_matrix(ds, m, Path("data"))
                truth[m] = eq.true_neighbors(gt, 7000, 10000)
                del gt

        lens = np.diff(corpus.offsets)[qids]
        per_m_hits = {}
        for m in METRIC_NAMES:
            w16 = weights[m].reshape(16, 1, 8).astype(np.float32)
            q = psi[qids].reshape(len(qids), 16, 1, 8)
            luts = np.sum((w16 * (q - books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
            top = eq.lookup_select(codes, luts, int(qids[0]), 250)
            gt = truth[m]
            h10 = np.array([len(set(gt[i].tolist()) & set(top[i, :10].tolist())) for i in range(len(qids))], dtype=np.float64) * 10.0
            h250 = np.array([len(set(gt[i].tolist()) & set(top[i, :250].tolist())) for i in range(len(qids))], dtype=np.float64) * 10.0
            per_m_hits[m] = (h10, h250)

        ds_res = {}
        for lo, hi in buckets:
            idx = np.flatnonzero((lens >= lo) & (lens <= hi))
            key = f"{lo}-{hi if hi < 99999 else 'inf'}"
            if len(idx) == 0:
                ds_res[key] = {"count": 0}
                continue
            ds_res[key] = {
                "count": int(len(idx)),
                "r10": {m: round(float(per_m_hits[m][0][idx].mean()), 2) for m in METRIC_NAMES},
                "c250": {m: round(float(per_m_hits[m][1][idx].mean()), 2) for m in METRIC_NAMES},
                "macro_r10": round(float(np.mean([per_m_hits[m][0][idx].mean() for m in METRIC_NAMES])), 2),
                "macro_c250": round(float(np.mean([per_m_hits[m][1][idx].mean() for m in METRIC_NAMES])), 2),
            }
        out[ds] = ds_res
        print(f"  {ds:8s}: " + " | ".join(
            f"{k}(n={v['count']}): C250={v['macro_c250']}%(E={v['c250']['erp']}%)"
            for k, v in ds_res.items() if v["count"] > 0
        ), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()
    t0 = time.time()
    payload = {}
    if 1 in args.parts:
        payload["part1_permutation_and_k"] = part1_permutation_and_k_sensitivity()
    if 2 in args.parts:
        payload["part2_porto1m_causal_audit"] = part2_porto1m_causal_audit()
    if 3 in args.parts:
        payload["part3_length_stratification"] = part3_length_stratification()
    payload["wall_sec"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nDIAGNOSTICS COMPLETE in {payload['wall_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
