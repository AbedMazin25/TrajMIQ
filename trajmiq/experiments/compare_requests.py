#!/usr/bin/env python3
"""Single-clock live interleaved RAM + 8-worker O_DIRECT NVMe head-to-head on Porto-1M:
  1. TrajMIQ-v3-RD-RQ16 + TrajMIQ-AQD v4 (conv_attn 200K, 100% raw-XY zero-PyTorch) at C=250 & C=500
  2. TrajMIQ-v3-RD-RQ16 + TrajMIQ-AQD v4 (conv_attn 50K,  100% raw-XY zero-PyTorch) at C=250 & C=500
  3. Same-fast-encoder 4x OPQ4 (v3 + AQD v4 200K!) at C=250 & C=875
  4. L16_8_4_MVVO (our 1-Lipschitz 4-measure analytical 16B record) at C=250 & C=500

Measures BOTH single-measure requests AND 4-measure bundled requests on ONE clock
(raw XY -> binary64 top-10 output) across 50 test queries x 4 measures = 200 requests!

From the repository root: NUMBA_NUM_THREADS=1 python3 -m trajmiq.experiments.compare_requests \
               --out results/trajmiq_r8/live_head2head.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter_ns
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import faiss
import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()

from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.budget_latency import Packed, lookup_select
from trajmiq.experiments.landmark_labels import ids as split_ids
from trajmiq.experiments.nvme_batch import PAGE, POINT, WORKERS, base
from trajmiq.experiments.landmarks_four_measures import (
    build_weight_grid, compute_gap_moments, erp_exact_val_top10, fit_1d_lloyd,
    quantize_1d, score_components_batch, select_top250,
)
from trajmiq.experiments.student_features import COS_8, KNOTS_33, QLEV_8, QSCALE_8, SIN_8, extract_single_z2_features
from trajmiq.experiments.student_v3 import extract_knots_seq33_density
from trajmiq.experiments.request_bundle import fetch_unique_nvme, scan_mvvo_topc
from trajmiq.experiments.residual_student import fit_rd_rq16_on_train, numpy_v4_forward_1
from trajmiq.experiments.teacher_vectors import load_v3_porto1m
from trajmiq.core.exact_bnb import metric2d_ieee

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")
Q_START = 999000


@nb.njit(fastmath=False)
def fast_streaming_rd_rq16(coarse_codes, resid_codes, luts16, act_c, act_r, pairs_a, pairs_b, act_p, cross, qid, depth):
    n = coarse_codes.shape[0]; n_c = act_c.shape[0]; n_r = act_r.shape[0]; n_p = act_p.shape[0]
    n_samp = 4096; samp = np.empty(n_samp, dtype=np.float32)
    if n_c == 5:
        c0, c1, c2, c3, c4 = act_c[0], act_c[1], act_c[2], act_c[3], act_c[4]
        l0, l1, l2, l3, l4 = luts16[c0], luts16[c1], luts16[c2], luts16[c3], luts16[c4]
        for k in range(n_samp):
            i = k * 244
            samp[k] = l0[coarse_codes[i, c0]] + l1[coarse_codes[i, c1]] + l2[coarse_codes[i, c2]] + l3[coarse_codes[i, c3]] + l4[coarse_codes[i, c4]]
    elif n_c == 8:
        c0, c1, c2, c3, c4, c5, c6, c7 = act_c[0], act_c[1], act_c[2], act_c[3], act_c[4], act_c[5], act_c[6], act_c[7]
        l0, l1, l2, l3, l4, l5, l6, l7 = luts16[c0], luts16[c1], luts16[c2], luts16[c3], luts16[c4], luts16[c5], luts16[c6], luts16[c7]
        for k in range(n_samp):
            i = k * 244
            samp[k] = (l0[coarse_codes[i, c0]] + l1[coarse_codes[i, c1]] + l2[coarse_codes[i, c2]] + l3[coarse_codes[i, c3]] +
                       l4[coarse_codes[i, c4]] + l5[coarse_codes[i, c5]] + l6[coarse_codes[i, c6]] + l7[coarse_codes[i, c7]])
    else:
        l0, l1, l2, l3, l4, l5, l6, l7, l8 = luts16[0], luts16[1], luts16[2], luts16[3], luts16[4], luts16[5], luts16[6], luts16[7], luts16[8]
        for k in range(n_samp):
            i = k * 244
            samp[k] = (l0[coarse_codes[i, 0]] + l1[coarse_codes[i, 1]] + l2[coarse_codes[i, 2]] + l3[coarse_codes[i, 3]] +
                       l4[coarse_codes[i, 4]] + l5[coarse_codes[i, 5]] + l6[coarse_codes[i, 6]] + l7[coarse_codes[i, 7]] + l8[coarse_codes[i, 8]])
    rank_cut = 24 if depth <= 250 else 40  # ~5,900 survivors for C=250; ~9,800 survivors for C=500
    c_cut = np.partition(samp, rank_cut)[rank_cut]
    best_d = np.full(depth, np.inf, dtype=np.float32)
    best_i = np.full(depth, -1, dtype=np.int64)
    thresh = np.float32(np.inf)
    for i in range(n):
        if n_c == 5:
            sc = l0[coarse_codes[i, c0]] + l1[coarse_codes[i, c1]] + l2[coarse_codes[i, c2]] + l3[coarse_codes[i, c3]] + l4[coarse_codes[i, c4]]
        elif n_c == 8:
            sc = (l0[coarse_codes[i, c0]] + l1[coarse_codes[i, c1]] + l2[coarse_codes[i, c2]] + l3[coarse_codes[i, c3]] +
                  l4[coarse_codes[i, c4]] + l5[coarse_codes[i, c5]] + l6[coarse_codes[i, c6]] + l7[coarse_codes[i, c7]])
        else:
            sc = (l0[coarse_codes[i, 0]] + l1[coarse_codes[i, 1]] + l2[coarse_codes[i, 2]] + l3[coarse_codes[i, 3]] +
                  l4[coarse_codes[i, 4]] + l5[coarse_codes[i, 5]] + l6[coarse_codes[i, 6]] + l7[coarse_codes[i, 7]] + l8[coarse_codes[i, 8]])
        if sc <= c_cut and i != qid:
            s = sc
            for j in range(n_r):
                r = act_r[j]; s += luts16[9 + r, resid_codes[i, r]]
            for j in range(n_p):
                p = act_p[j]; pa = pairs_a[p]; pb = pairs_b[p]
                ca = coarse_codes[i, pa] if pa < 9 else resid_codes[i, pa - 9]
                cb = coarse_codes[i, pb] if pb < 9 else resid_codes[i, pb - 9]
                s += cross[p, ca, cb]
            if s < thresh or (s == thresh and i < best_i[depth - 1]):
                pos = depth - 1
                while pos > 0 and (s < best_d[pos - 1] or (s == best_d[pos - 1] and i < best_i[pos - 1])):
                    best_d[pos] = best_d[pos - 1]; best_i[pos] = best_i[pos - 1]; pos -= 1
                best_d[pos] = s; best_i[pos] = i; thresh = best_d[depth - 1]
    return best_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=50)
    ap.add_argument('--paired-replay', type=Path, help='Use a disjoint query manifest from paired_replay.py')
    ap.add_argument('--matched-scan', action='store_true', help='Use the frozen policies and common scan control')
    ap.add_argument('--erp-budget', action='store_true', help='Matched RAM sweep with additional landmark precision')
    ap.add_argument('--teacher-only', action='store_true', help='Rebuild full-scan quality results without students, landmarks or direct I/O')
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.erp_budget and not (args.paired_replay and args.matched_scan):
        ap.error('--erp-budget requires --paired-replay and --matched-scan')
    if args.teacher_only and (args.matched_scan or not args.paired_replay):
        ap.error('--teacher-only needs --paired-replay and is separate from --matched-scan')
    if args.out.exists():
        raise FileExistsError(args.out)
    t0 = time.time()

    req.single_thread_cpu()
    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    xy_all, offsets = corpus.slice_xy_packed()
    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)
    gt1000 = {} if args.paired_replay is not None else {m: np.load(f"results/trajmiq_r7/gt1000/top10_{m}.npy", allow_pickle=False) for m in METRICS4}

    print("1. Building TrajMIQ-v3-RD-RQ16, 4x OPQ4 (v3), and L16_8_4_MVVO...", flush=True)
    model_t, psi, gates, _ = load_v3_porto1m(Path("model/checkpoints/trajmiq_v3_porto1m_s2021_shared"), norm)
    del model_t
    mu_tr, rms_scale, psi_w, alloc, stages, _ = fit_rd_rq16_on_train(psi, gates)

    coarse_blocks = [b for b in range(16) if alloc[b] > 0]
    if list(alloc) != [2,1,0,0,0,0,2,2,2,1,0,0,1,0,3,2]:
        raise RuntimeError(f'This replay implements the reported allocation only. Observed {alloc}')
    coarse_codes = np.ascontiguousarray(np.column_stack([stages[b][0][0] for b in coarse_blocks]), dtype=np.uint8)
    coarse_books = [stages[b][0][1] for b in coarse_blocks]
    resid_cols, resid_block, resid_books = [], [], []
    for b in coarse_blocks:
        for s_idx in range(1, alloc[b]):
            resid_cols.append(stages[b][s_idx][0]); resid_block.append(b); resid_books.append(stages[b][s_idx][1])
    resid_codes = np.ascontiguousarray(np.column_stack(resid_cols), dtype=np.uint8)

    all_books_16 = coarse_books + resid_books; all_blocks_16 = coarse_blocks + resid_block
    block_slots = {b: [idx for idx, blk in enumerate(all_blocks_16) if blk == b] for b in range(16)}
    pairs_a_l, pairs_b_l, pair_blk_l = [], [], []
    for b in coarse_blocks:
        sl = block_slots[b]
        for i in range(len(sl)):
            for j in range(i + 1, len(sl)):
                pairs_a_l.append(sl[i]); pairs_b_l.append(sl[j]); pair_blk_l.append(b)
    pairs_a = np.array(pairs_a_l, dtype=np.int32); pairs_b = np.array(pairs_b_l, dtype=np.int32)

    cross_m, act_c_m, act_r_m, act_p_m, cw_m, cn2_m = {}, {}, {}, {}, {}, {}
    for m in METRICS4:
        g_eff = (gates[m] / rms_scale).reshape(16, 8).astype(np.float32)
        act_c_m[m] = np.array([i for i, b in enumerate(coarse_blocks) if float(np.max(np.abs(g_eff[b]))) >= 1e-8], dtype=np.int32)
        act_r_m[m] = np.array([i for i, b in enumerate(resid_block) if float(np.max(np.abs(g_eff[b]))) >= 1e-8], dtype=np.int32)
        act_p_m[m] = np.array([p for p, b in enumerate(pair_blk_l) if float(np.max(np.abs(g_eff[b]))) >= 1e-8], dtype=np.int32)
        cw = [(all_books_16[i] * g_eff[all_blocks_16[i]][None, :]).astype(np.float32) for i in range(16)]
        cn2 = [np.sum(cw[i] * cw[i], axis=-1).astype(np.float32) for i in range(16)]
        cr = np.zeros((len(pairs_a), 256, 256), dtype=np.float32)
        for p in act_p_m[m]: cr[p] = 2.0 * (cw[pairs_a[p]] @ cw[pairs_b[p]].T)
        cross_m[m] = np.ascontiguousarray(cr, dtype=np.float32); cw_m[m] = cw; cn2_m[m] = cn2

    # Same-encoder 4x OPQ4 (on v3 psi!)
    opq4_idx = {m: Packed(psi * gates[m], np.flatnonzero(gates[m] > 0), True) for m in METRICS4}

    def make_luts16(q_raw, m):
        qw = ((q_raw - mu_tr[0]) * rms_scale).reshape(16, 8)
        g_eff = (gates[m] / rms_scale).reshape(16, 8).astype(np.float32)
        luts = np.zeros((16, 256), dtype=np.float32); cw = cw_m[m]; cn2 = cn2_m[m]
        for i in act_c_m[m]:
            b = coarse_blocks[i]; qwb = (qw[b] * g_eff[b]).astype(np.float32)
            luts[i] = np.sum((qwb[None, :] - cw[i]) ** 2, axis=-1, dtype=np.float32)
        for r in act_r_m[m]:
            b = resid_block[r]; qwb = (qw[b] * g_eff[b]).astype(np.float32)
            luts[9 + r] = cn2[9 + r] - 2.0 * (cw[9 + r] @ qwb)
        return luts

    if args.teacher_only:
        import hashlib
        from trajmiq.experiments.matched_scan import gallery, common_scan, residual
        from trajmiq.experiments.paired_replay import digest, ids
        raw = args.paired_replay.read_bytes()
        labels = json.loads(raw)
        if (labels['qids'] != ids().tolist() or labels['norm'] != norm.preproc_hash
                or labels['xy'] != digest(xy_all) or labels['offsets'] != digest(offsets)
                or labels['gap'] != list(norm.erp_gap)):
            raise ValueError('Expected matching Porto-1M data and exact reference queries')
        manifest = dict(manifest=hashlib.sha256(raw).hexdigest(),
                        hashes=[digest(coarse_codes), digest(resid_codes)])
        def score(z, m, j, q, c, screen, is_landmark):
            if screen or is_landmark:
                raise ValueError('Teacher-only mode requires a full learned scan')
            lut = make_luts16(z, m)
            tables = (lut, pairs_a, pairs_b, act_r_m[m], act_p_m[m], cross_m[m])
            return common_scan(coarse_codes, resid_codes, lut, residual, tables, q, c, False, True)
        return gallery(args.out, labels, manifest, psi, gates, opq4_idx, score)

    # Load AQD v4 bare-NumPy weights (200K & 50K)
    w_200k = dict(np.load("results/trajmiq_r8/aqd_v4_conv_attn_200k.npz", allow_pickle=False))
    w_50k = dict(np.load("results/trajmiq_r8/aqd_v4_conv_attn_gpu.npz", allow_pickle=False))

    # Build L16_8_4_MVVO (same frozen validation policy)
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
    piv_book8 = lb16[:8]; piv_book8_c = np.minimum(piv_book8, piv_gap_d[:, None])
    ep_book4 = lb16[12:16].astype(np.float64); ext_books4 = [b.astype(np.float64) for b in m_books]
    val_ids = split_ids()[1].astype(np.int64)
    val_gt = {} if args.matched_scan else {m: (erp_exact_val_top10(xy_all, offsets, val_ids, 999800, gx, gy) if m == "erp"
                  else np.asarray(json.loads(Path(f"results/trajmiq_r5/labels/{m}.json").read_text())["val_top10"], dtype=np.int64))
              for m in METRICS4}
    mvvo_w = {}
    if args.matched_scan:
        if not args.paired_replay or args.out.exists():
            raise ValueError('Need reference labels and a new destination')
        frozen = json.loads((args.paired_replay.parent / 'replay.json').read_text())
        mvvo_w = {m:np.asarray(frozen['weights'][m], np.float64) for m in METRICS4}
    for mid, m in enumerate(() if args.matched_scan else METRICS4):
        samp = [[] for _ in range(8)]
        for vi in range(32):
            q = int(val_ids[vi]); x12 = lm.encode_query(corpus.get_traj(q), piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[q]; dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            comp = score_components_batch(mvvo_codes, dl_r, dl_c, de, dx, mid, 999800)
            for ci in range(8):
                med = float(np.median(comp[ci]))
                if med > 1e-12: samp[ci].append(med)
        scales = np.array([float(np.median(s)) if s else 1.0 for s in samp], dtype=np.float64)
        grid = build_weight_grid(mid, 4, scales)
        hits = np.zeros((len(grid), 2), dtype=np.int64)
        for vi in range(len(val_ids)):
            q = int(val_ids[vi]); x12 = lm.encode_query(corpus.get_traj(q), piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[q]; dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            comp = score_components_batch(mvvo_codes, dl_r, dl_c, de, dx, mid, 999800)
            tset = set(val_gt[m][vi].tolist())
            for gi, w in enumerate(grid):
                ids = select_top250(comp, q, w)
                hits[gi, 0] += len(tset & set(ids[:10].tolist())); hits[gi, 1] += len(tset & set(ids.tolist()))
        mvvo_w[m] = grid[int(max(range(len(grid)), key=lambda i: (hits[i, 1], hits[i, 0], -i)))]

    def enc_aqd(qxy, w):
        si = extract_knots_seq33_density(qxy, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        fi = extract_single_z2_features(qxy, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        return numpy_v4_forward_1(si, *fi, w, "conv_attn")

    def enc_mvvo(trip, qxy):
        x12 = lm.encode_query(trip, piv8)
        mom = compute_gap_moments(qxy, np.array([0, len(qxy)], dtype=np.int64), gx, gy)[0]
        return x12, mom

    def run_scan(arm, m, mid, q, z, mv, depth):
        if arm.startswith("trajmiq_"):
            return fast_streaming_rd_rq16(coarse_codes, resid_codes, make_luts16(z, m),
                                          act_c_m[m], act_r_m[m], pairs_a, pairs_b, act_p_m[m], cross_m[m], q, depth)
        elif arm == "opq4_aqd":
            db = opq4_idx[m]
            return lookup_select(db.codes, db.lookup(z * gates[m]), q, depth)[0]
        else:
            x12, mom = mv
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            dx = np.stack([(ext_books4[r] - float(mom[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            return scan_mvvo_topc(mvvo_codes, dl_r, dl_c, de, dx, mvvo_w[m], mid, q, depth)

    if args.paired_replay is not None:
        from trajmiq.experiments.paired_replay import replay
        if coarse_blocks != [0, 1, 6, 7, 8, 9, 12, 14, 15] or resid_codes.shape != (1_000_000, 7):
            raise RuntimeError('Different residual index')
        if args.erp_budget:
            from trajmiq.experiments.erp_budget import run_budget
            return run_budget(args, corpus, norm, xy_all, offsets, enc_aqd, enc_mvvo,
                              w_50k, w_200k, make_luts16, coarse_codes, resid_codes, pairs_a, pairs_b,
                              act_r_m, act_p_m, cross_m, mvvo_codes, piv8, piv_book8, ep_book4,
                              ext_books4, mvvo_w, frozen, moments)
        if args.matched_scan:
            from trajmiq.experiments.matched_scan import run
            return run(args, corpus, norm, xy_all, offsets, psi, gates, opq4_idx, enc_aqd, enc_mvvo,
                       w_50k, w_200k, make_luts16, coarse_codes, resid_codes, pairs_a, pairs_b,
                       act_c_m, act_r_m, act_p_m, cross_m, mvvo_codes, piv_book8, ep_book4,
                       ext_books4, mvvo_w, frozen)
        return replay(args, corpus, norm, xy_all, offsets, enc_aqd, enc_mvvo, run_scan,
                      w_50k, w_200k, mvvo_w, coarse_codes, resid_codes, mvvo_codes, cross_m)

    # Warmup JIT
    tr0 = corpus.get_traj(0); xy0 = np.ascontiguousarray(tr0[:, :2], dtype=np.float64)
    z0 = enc_aqd(xy0, w_200k); mv0 = enc_mvvo(tr0, xy0)
    for arm in ("trajmiq_aqd200k", "opq4_aqd", "mvvo16"):
        for mid, m in enumerate(METRICS4):
            _ = run_scan(arm, m, mid, 0, z0, mv0, 250)

    qids = list(range(999800, 999800 + args.n_queries))
    nvme_path = Path("results/trajmiq_ssd/porto.xy64")
    has_nvme = nvme_path.is_file()

    cases = [
        ("trajmiq_aqd200k", 250), ("trajmiq_aqd200k", 500),
        ("trajmiq_aqd50k",  250), ("trajmiq_aqd50k",  500),
        ("opq4_aqd",      250), ("opq4_aqd",      875),
        ("mvvo16",        250), ("mvvo16",        500),
    ]

    results = {"single": {}, "bundle4": {}}
    with ExitStack() as stack:
        readers = pool = None
        if has_nvme:
            fd = os.open(str(nvme_path), os.O_RDONLY | os.O_DIRECT)
            stack.callback(os.close, fd)
            extent = base.round_up(PAGE - 1 + int(np.diff(offsets).max()) * POINT)
            readers = []
            for _ in range(WORKERS):
                sc = stack.enter_context(mmap.mmap(-1, extent))
                mv_buf = stack.enter_context(memoryview(sc)); mv_buf[:] = bytes(extent)
                r = base.Direct(fd, mv_buf); r.fd = fd; r.buf = mv_buf
                readers.append(r)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
            bar = Barrier(WORKERS, timeout=20)
            for f in [pool.submit(bar.wait) for _ in readers]: f.result()

        print(f"\n=== SINGLE-CLOCK LIVE SINGLE-MEASURE ({args.n_queries}q x 4 measures) ===", flush=True)
        for arm, depth in cases:
            for med in (["ram", "nvme"] if has_nvme else ["ram"]):
                tot, enc, scn, ref, hits = [], [], [], [], []
                by_m = {m: [] for m in METRICS4}
                for q in qids:
                    trip = corpus.get_traj(q); qxy = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
                    for mid, m in enumerate(METRICS4):
                        a0 = perf_counter_ns()
                        if arm == "mvvo16":
                            z, mv = None, enc_mvvo(trip, qxy)
                        elif arm == "trajmiq_aqd50k":
                            z, mv = enc_aqd(qxy, w_50k), None
                        else:
                            z, mv = enc_aqd(qxy, w_200k), None
                        a1 = perf_counter_ns()
                        ids = run_scan(arm, m, mid, q, z, mv, depth)
                        a2 = perf_counter_ns()
                        if med == "ram":
                            d = req.e2e.exact_distances(qxy, ids, q, mid, gx, gy, xy_all, offsets)
                        else:
                            fetched, _ = fetch_unique_nvme(pool, readers, ids, offsets)
                            d = np.array([metric2d_ieee(qxy, fetched[int(cid)], mid, gx, gy) for cid in ids], dtype=np.float64)
                        ans = ids[np.lexsort((ids, d))[:10]]
                        a3 = perf_counter_ns()
                        h = len(set(ans.tolist()) & set(gt1000[m][q - Q_START].tolist())) * 10.0
                        hits.append(h); by_m[m].append(h)
                        enc.append((a1 - a0) / 1e6); scn.append((a2 - a1) / 1e6); ref.append((a3 - a2) / 1e6); tot.append((a3 - a0) / 1e6)
                k = f"{arm}_C{depth}_{med}"
                results["single"][k] = {
                    "recall4": round(float(np.mean(hits)), 2),
                    "by_metric": {m: round(float(np.mean(by_m[m])), 2) for m in METRICS4},
                    "mean_ms": round(float(np.mean(tot)), 3),
                    "p95_ms": round(float(np.percentile(tot, 95)), 3),
                    "enc_ms": round(float(np.mean(enc)), 3),
                    "scn_ms": round(float(np.mean(scn)), 3),
                    "ref_ms": round(float(np.mean(ref)), 3),
                }
                v = results["single"][k]
                print(f"  {k:26s} | 4M={v['recall4']:5.2f}% (E={v['by_metric']['erp']:5.2f}%) | total={v['mean_ms']:6.2f} ms (p95={v['p95_ms']:6.2f}; enc={v['enc_ms']:.2f} scn={v['scn_ms']:.2f} ref={v['ref_ms']:.2f})", flush=True)

        print(f"\n=== SINGLE-CLOCK LIVE 4-MEASURE BUNDLES ({args.n_queries}q, 1 shared encode + union fetch) ===", flush=True)
        for arm, depth in [("trajmiq_aqd200k", 250), ("trajmiq_aqd200k", 500), ("opq4_aqd", 875), ("mvvo16", 250), ("mvvo16", 500)]:
            for med in (["ram", "nvme"] if has_nvme else ["ram"]):
                tot, enc, scn, ref, uniq, hits = [], [], [], [], [], []
                for q in qids:
                    trip = corpus.get_traj(q); qxy = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
                    a0 = perf_counter_ns()
                    z, mv = (None, enc_mvvo(trip, qxy)) if arm == "mvvo16" else (enc_aqd(qxy, w_200k), None)
                    a1 = perf_counter_ns()
                    lists = [run_scan(arm, m, mid, q, z, mv, depth) for mid, m in enumerate(METRICS4)]
                    a2 = perf_counter_ns()
                    u_ids = np.unique(np.concatenate(lists)); uniq.append(len(u_ids))
                    if med == "nvme":
                        fetched, _ = fetch_unique_nvme(pool, readers, u_ids, offsets)
                        for mid, m in enumerate(METRICS4):
                            ids = lists[mid]
                            d = np.array([metric2d_ieee(qxy, fetched[int(cid)], mid, gx, gy) for cid in ids], dtype=np.float64)
                            ans = ids[np.lexsort((ids, d))[:10]]
                            hits.append(len(set(ans.tolist()) & set(gt1000[m][q - Q_START].tolist())) * 10.0)
                    else:
                        for mid, m in enumerate(METRICS4):
                            ids = lists[mid]
                            d = req.e2e.exact_distances(qxy, ids, q, mid, gx, gy, xy_all, offsets)
                            ans = ids[np.lexsort((ids, d))[:10]]
                            hits.append(len(set(ans.tolist()) & set(gt1000[m][q - Q_START].tolist())) * 10.0)
                    a3 = perf_counter_ns()
                    enc.append((a1 - a0) / 1e6); scn.append((a2 - a1) / 1e6); ref.append((a3 - a2) / 1e6); tot.append((a3 - a0) / 1e6)
                k = f"b4_{arm}_C{depth}_{med}"
                results["bundle4"][k] = {
                    "recall4": round(float(np.mean(hits)), 2),
                    "bundle_ms": round(float(np.mean(tot)), 3),
                    "per_m_ms": round(float(np.mean(tot)) / 4.0, 3),
                    "p95_ms": round(float(np.percentile(tot, 95)), 3),
                    "enc_ms": round(float(np.mean(enc)), 3),
                    "scn4_ms": round(float(np.mean(scn)), 3),
                    "ref4_ms": round(float(np.mean(ref)), 3),
                    "uniq_ids": round(float(np.mean(uniq)), 1),
                }
                v = results["bundle4"][k]
                print(f"  {k:28s} | 4M={v['recall4']:5.2f}% | bundle={v['bundle_ms']:6.2f} ms ({v['per_m_ms']:5.2f} ms/m; p95={v['p95_ms']:6.2f}) | uniq={v['uniq_ids']:.1f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"wall_sec": round(time.time() - t0, 1), **results}, indent=2) + "\n")
    print(f"\nLIVE HEAD-TO-HEAD COMPLETE in {round(time.time()-t0, 1)}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
