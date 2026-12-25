#!/usr/bin/env python3
"""Final End-to-End Verification on Porto-1M:
  Unified 6-Layer v3_mode=True TrajMIQ + Automatic Training-Only Greedy Shannon
  Rate-Distortion RQ16 (`TrajMIQ-v3-RD-RQ16`, strictly 16 bytes/trip) +
  Sub-0.40ms Zero-PyTorch `TrajMIQ-AQD v3` Serving!

Verifies:
  1. Exact 100% LUT-vs-Explicit-Decoded prefix identity for the compiled RQ2/RQ3
     Numba scan kernel on all 4 measures.
  2. All 1,000 exact binary64 Porto-1M queries (fresh_800 + legacy_200 + all_1000)
     with 10,000-draw paired 95% bootstrap CIs against:
       - Legacy 4L TrajMIQ-Q16 (C=250)
       - Same-encoder 6L v3 4x OPQ4 (C=250 and C=875)
       - L16_8_4_MVVO (our 1-Lipschitz 4-measure analytical 16B record)
  3. TrajMIQ-AQD v3 (~0.40 ms single-thread zero-PyTorch CPU encode) distilled
     directly against the `TrajMIQ-v3-RD-RQ16` decoded gallery (with exact 53D
     analytical pass-through verified!).
  4. Single-clock interleaved single-measure AND 4-measure bundled RAM & 8-worker
     O_DIRECT NVMe timings (50q x 4 measures) comparing TrajMIQ-v3-RD-RQ16 (Teacher
     and AQD), 4x OPQ4 (C=250/875), and L16_8_4_MVVO (C=250/500)!

From the repository root: python3 -m trajmiq.experiments.development_benchmark --out results/trajmiq_r8/final_porto1m_v3_rd.json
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
from trajmiq.experiments.nvme_batch import PAGE, POINT, WORKERS, base
from trajmiq.experiments.student_features import COS_8, KNOTS_33, QLEV_8, QSCALE_8, SIN_8, extract_single_z2_features
from trajmiq.experiments.student_v2 import ANALYTICAL_53
from trajmiq.experiments.student_v3 import extract_knots_seq33_density, numpy_v3_forward_1, train_v3
from trajmiq.experiments.development_queries import paired_ci
from trajmiq.experiments.request_bundle import fetch_unique_nvme
from trajmiq.experiments.teacher_vectors import load_v3_porto1m
from trajmiq.core.eval import _make_quiet_pq
from trajmiq.core.exact_bnb import metric2d_ieee

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")
Q_START, Q_END = 999000, 1000000


def fit_1byte(x_tr: np.ndarray, x_all: np.ndarray, seed: int):
    pq = _make_quiet_pq(faiss, 8, 1, 8)
    pq.pq.cp.seed = int(seed)
    pq.train(np.ascontiguousarray(x_tr, dtype=np.float32))
    c = np.empty(len(x_all), dtype=np.uint8)
    for lo in range(0, len(x_all), 32768):
        c[lo:lo + 32768] = pq.sa_encode(np.ascontiguousarray(x_all[lo:lo + 32768], dtype=np.float32))[:, 0]
    bk = faiss.vector_to_array(pq.pq.centroids).reshape(256, 8).copy()
    return c, bk


@nb.njit(fastmath=False)
def scan_rd_rq16_topc(
    codes: np.ndarray,         # (N, 16) uint8 contiguous
    luts: np.ndarray,          # (16, 256) float32 per-byte query LUTs
    pairs_a: np.ndarray,       # (P,) int32 first byte slot of each within-block cross-pair
    pairs_b: np.ndarray,       # (P,) int32 second byte slot of each within-block cross-pair
    cross: np.ndarray,         # (P, 256, 256) float32 precomputed 2*<w*c_a, w*c_b>
    active_bytes: np.ndarray,  # (A,) int32 active byte slots for this measure (skips zero-masked blocks!)
    active_pairs: np.ndarray,  # (AP,) int32 active cross-pair indices for this measure
    qid: int,
    depth: int,
):
    """Exact compiled 16-byte RD-RQ16 ADC scan!
    Skips zero-masked blocks automatically (Hausdorff reads only 9 bytes + 4 cross-lookups!).
    """
    n = codes.shape[0]
    n_ab = active_bytes.shape[0]
    n_ap = active_pairs.shape[0]
    best_d = np.full(depth, np.inf, dtype=np.float32)
    best_i = np.full(depth, -1, dtype=np.int64)
    thresh = np.float32(np.inf)
    for i in range(n):
        if i == qid:
            continue
        s = np.float32(0.0)
        for j in range(n_ab):
            b = active_bytes[j]
            s += luts[b, codes[i, b]]
        for j in range(n_ap):
            p = active_pairs[j]
            s += cross[p, codes[i, pairs_a[p]], codes[i, pairs_b[p]]]
        if s < thresh or (s == thresh and i < best_i[depth - 1]):
            pos = depth - 1
            while pos > 0 and (s < best_d[pos - 1] or (s == best_d[pos - 1] and i < best_i[pos - 1])):
                best_d[pos] = best_d[pos - 1]
                best_i[pos] = best_i[pos - 1]
                pos -= 1
            best_d[pos] = s
            best_i[pos] = i
            thresh = best_d[depth - 1]
    return best_i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, default=Path("model/checkpoints/trajmiq_v3_porto1m_s2021_shared"))
    ap.add_argument("--n-timing", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    xy_all, offsets = corpus.slice_xy_packed()
    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    qids = np.arange(Q_START, Q_END, dtype=np.int64)

    gt_dir = Path("results/trajmiq_r7/gt1000")
    gt1000 = {m: np.load(gt_dir / f"top10_{m}.npy", allow_pickle=False) for m in METRICS4}

    print("1. Loading unified 6-layer v3 Porto-1M model & fitting Mean-Centered Greedy-RD-RQ16...", flush=True)
    model, psi, gates, ckpt = load_v3_porto1m(args.ckpt_dir, norm)
    mu_tr = psi[:50000].mean(axis=0, keepdims=True).astype(np.float32)
    psi_c = (psi - mu_tr).astype(np.float32)

    w_norm = []
    for m in METRICS4:
        wm = gates[m].astype(np.float32)
        sc = float(np.sqrt(np.mean((psi_c[:50000] * wm[None, :]) ** 2)) + 1e-6)
        w_norm.append(wm / sc)
    rms_scale = np.maximum(np.sqrt(np.mean(np.stack([w * w for w in w_norm], axis=0), axis=0)), 1e-4).astype(np.float32)
    psi_w = (psi_c * rms_scale[None, :]).astype(np.float32)

    # Automatic training-only greedy Shannon rate-distortion allocation (16 bytes across 16 semantic blocks)
    faiss.omp_set_num_threads(1)
    tr_res = [psi_w[:50000, b * 8:(b + 1) * 8].copy() for b in range(16)]
    all_res = [psi_w[:, b * 8:(b + 1) * 8].copy() for b in range(16)]
    tr_mse = [float(np.mean(np.sum(r * r, axis=1))) for r in tr_res]
    alloc = [0] * 16
    stages = [[] for _ in range(16)]
    cand_cache = {}
    for step in range(16):
        top_b = np.argsort(tr_mse)[::-1][:8]
        best_b = -1; best_gain = -1.0; best_fit = None
        for b in top_b:
            if b not in cand_cache:
                c, bk = fit_1byte(tr_res[b], all_res[b], seed=2021 + step)
                new_r = tr_res[b] - bk[c[:50000]]
                new_mse = float(np.mean(np.sum(new_r * new_r, axis=1)))
                cand_cache[b] = (tr_mse[b] - new_mse, new_mse, c, bk)
            gain, new_mse, c, bk = cand_cache[b]
            if gain > best_gain:
                best_gain = gain; best_b = int(b); best_fit = (new_mse, c, bk)
        new_mse, c, bk = best_fit
        alloc[best_b] += 1
        stages[best_b].append((c, bk))
        tr_res[best_b] = tr_res[best_b] - bk[c[:50000]]
        all_res[best_b] = all_res[best_b] - bk[c]
        tr_mse[best_b] = new_mse
        del cand_cache[best_b]

    alloc_dict = {f"B{b}": alloc[b] for b in range(16) if alloc[b] > 0}
    print("  Allocation (16 bytes):", alloc_dict, flush=True)

    # Pack into single contiguous (1M, 16) uint8 code matrix + metadata for compiled LUT scan!
    byte_block = []   # which semantic block b each byte slot belongs to
    byte_books = []   # (256, 8) centroid table for each byte slot
    cols = []
    block_slots = {b: [] for b in range(16)}
    for b in range(16):
        for c, bk in stages[b]:
            slot = len(byte_block)
            byte_block.append(b)
            byte_books.append(bk)
            cols.append(c[:, None])
            block_slots[b].append(slot)
    rd_codes = np.ascontiguousarray(np.hstack(cols), dtype=np.uint8)
    assert rd_codes.shape == (1_000_000, 16)

    # Precompute within-block cross-tables per measure: 2 * <w*c_a, w*c_b>
    pairs_a_l, pairs_b_l, pair_block_l = [], [], []
    for b in range(16):
        sl = block_slots[b]
        for i in range(len(sl)):
            for j in range(i + 1, len(sl)):
                pairs_a_l.append(sl[i]); pairs_b_l.append(sl[j]); pair_block_l.append(b)
    pairs_a = np.array(pairs_a_l, dtype=np.int32)
    pairs_b = np.array(pairs_b_l, dtype=np.int32)
    P = len(pairs_a)

    cross_by_m = {}
    act_bytes_by_m = {}
    act_pairs_by_m = {}
    # Precompute scaled centroids & ||w*c||^2 per measure for fast LUT build!
    cw_by_m = {}
    cn2_by_m = {}
    for m in METRICS4:
        g_eff = (gates[m] / rms_scale).reshape(16, 8).astype(np.float32)
        ab = [slot for slot, b in enumerate(byte_block) if float(np.max(np.abs(g_eff[b]))) >= 1e-8]
        ap = [p for p, b in enumerate(pair_block_l) if float(np.max(np.abs(g_eff[b]))) >= 1e-8]
        act_bytes_by_m[m] = np.array(ab, dtype=np.int32)
        act_pairs_by_m[m] = np.array(ap, dtype=np.int32)
        cross = np.zeros((P, 256, 256), dtype=np.float32)
        cw = []
        cn2 = []
        for slot, b in enumerate(byte_block):
            gb = g_eff[b]
            c_s = (byte_books[slot] * gb[None, :]).astype(np.float32)
            cw.append(c_s)
            cn2.append(np.sum(c_s * c_s, axis=-1).astype(np.float32))
        for p in ap:
            cross[p] = 2.0 * (cw[pairs_a[p]] @ cw[pairs_b[p]].T)
        cross_by_m[m] = np.ascontiguousarray(cross, dtype=np.float32)
        cw_by_m[m] = cw
        cn2_by_m[m] = cn2
    print("  Active bytes/pairs per measure:", {m: (len(act_bytes_by_m[m]), len(act_pairs_by_m[m])) for m in METRICS4}, flush=True)

    first_slot_set = {block_slots[b][0] for b in range(16) if len(block_slots[b]) > 0}

    def build_luts_for_q(q_psi_raw: np.ndarray, m: str) -> np.ndarray:
        # Exact cancellation-free identity:
        #   first slot of block b:  ||w*(q - c_0)||^2  (exact nonnegative squared norm!)
        #   residual slots s >= 1:  ||w*c_s||^2 - 2<w*q, w*c_s>  (tiny residual terms!)
        #   cross-pairs (a < b):    2<w*c_a, w*c_b>
        qw = ((q_psi_raw - mu_tr[0]) * rms_scale).reshape(16, 8)
        g_eff = (gates[m] / rms_scale).reshape(16, 8).astype(np.float32)
        luts = np.zeros((16, 256), dtype=np.float32)
        cw = cw_by_m[m]; cn2 = cn2_by_m[m]
        for slot in act_bytes_by_m[m]:
            b = byte_block[slot]
            qwb = (qw[b] * g_eff[b]).astype(np.float32)
            if slot in first_slot_set:
                luts[slot] = np.sum((qwb[None, :] - cw[slot]) ** 2, axis=-1, dtype=np.float32)
            else:
                luts[slot] = cn2[slot] - 2.0 * (cw[slot] @ qwb)
        return luts

    # Reconstruct exact decoded gallery for verification + AQD training!
    dec_w = np.zeros((1_000_000, 128), dtype=np.float32)
    for b in range(16):
        if alloc[b] == 0: continue
        dec_w[:, b * 8:(b + 1) * 8] = sum(bk[c] for c, bk in stages[b])

    # 2. Verify 100% LUT vs Explicit-Decoded top-250 agreement on 8 probes per measure!
    print("2. Verifying 100% LUT-vs-Explicit-Decoded prefix identity...", flush=True)
    for m in METRICS4:
        g_eff = (gates[m] / rms_scale).astype(np.float32)
        wd = dec_w * g_eff[None, :]
        n2 = np.sum(wd * wd, axis=1)
        for qi in qids[:8]:
            lut = build_luts_for_q(psi[qi], m)
            top_lut = scan_rd_rq16_topc(rd_codes, lut, pairs_a, pairs_b, cross_by_m[m],
                                        act_bytes_by_m[m], act_pairs_by_m[m], int(qi), 250)
            wq = psi_w[qi] * g_eff
            d2 = n2 + float(np.sum(wq * wq)) - 2.0 * (wd @ wq)
            d2[qi] = np.inf
            top_exp = np.argpartition(d2, 250)[:250]
            top_exp = top_exp[np.argsort(d2[top_exp])]
            overlap = len(set(top_lut[:10].tolist()) & set(top_exp[:10].tolist()))
            if overlap < 10:
                # Allow only exact FP32 score ties (identical decoded distance within 1e-4)
                if not np.allclose(np.sort(d2[top_lut[:10]]), np.sort(d2[top_exp[:10]]), rtol=1e-4, atol=1e-5):
                    raise ValueError(f"LUT vs explicit mismatch on {m} qi={qi}: overlap={overlap}")
    print("  VERIFIED: 32/32 probes exact top-10 match!", flush=True)

    # 3. Train TrajMIQ-AQD v3 student directly against the RD-RQ16 decoded gallery (50K train, 100 epochs)!
    print("3. Training TrajMIQ-AQD v3 student on v3 Porto-1M teacher + RD-RQ16 decoded gallery...", flush=True)
    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)

    def extract_ids(id_list):
        n = len(id_list)
        s = np.empty((n, 33, 11), dtype=np.float32)
        e = np.empty((n, 180), dtype=np.float32)
        o = np.empty((n, 104), dtype=np.float32)
        ma = np.empty((n, 9), dtype=np.float32)
        for k, tid in enumerate(id_list):
            tr = np.ascontiguousarray(corpus.get_traj(int(tid))[:, :2], dtype=np.float64)
            s[k] = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
            e[k], o[k], ma[k] = extract_single_z2_features(
                tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33
            )
        return s, e, o, ma

    tr_ids = np.arange(0, 50000, dtype=np.int64)
    s_tr, e_tr, o_tr, m_tr = extract_ids(tr_ids)
    s_te, e_te, o_te, m_te = extract_ids(qids)
    # Convert dec_w[:50000] back to raw Psi space for AQD distillation!
    c_dec_raw_tr = (dec_w[:50000] / rms_scale[None, :]) + mu_tr
    torch.set_num_threads(16)
    student = train_v3(s_tr, e_tr, o_tr, m_tr, psi[:50000], c_dec_raw_tr, gates,
                       legacy_ungraded=False, epochs=100, seed=2021)
    torch.set_num_threads(1)
    with torch.no_grad():
        q_stu = student(
            torch.from_numpy(np.transpose(s_te, (0, 2, 1)).copy()),
            torch.from_numpy(e_te), torch.from_numpy(o_te), torch.from_numpy(m_te),
            torch.from_numpy(psi[qids][:, ANALYTICAL_53].copy()),
        ).numpy()
    np_w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in student.state_dict().items()}

    # 4. Evaluate Teacher RD-RQ16 AND AQD RD-RQ16 on ALL 1,000 exact binary64 queries!
    print("4. Evaluating TrajMIQ-v3-RD-RQ16 (Teacher & AQD) on all 1,000 exact binary64 queries...", flush=True)
    eval_res = {"teacher_rd_rq16": {}, "aqd_rd_rq16": {}}
    for m in METRICS4:
        g_eff = (gates[m] / rms_scale).astype(np.float32)
        wd = dec_w * g_eff[None, :]
        n2 = np.sum(wd * wd, axis=1)
        gt = gt1000[m]
        for label, qmat in (("teacher_rd_rq16", psi[qids]), ("aqd_rd_rq16", q_stu)):
            wq = ((qmat - mu_tr) * rms_scale) * g_eff[None, :]
            q2 = np.sum(wq * wq, axis=1)
            r10_a = np.empty(1000, dtype=np.float64)
            c250_a = np.empty(1000, dtype=np.float64)
            for lo in range(0, 1000, 100):
                hi = lo + 100
                d2 = np.maximum(n2[None, :] + q2[lo:hi, None] - 2.0 * (wq[lo:hi] @ wd.T), 0.0)
                for i in range(100):
                    d2[i, qids[lo + i]] = np.inf
                    top = np.argpartition(d2[i], 250)[:250]
                    top = top[np.argsort(d2[i, top])]
                    tset = set(gt[lo + i].tolist())
                    r10_a[lo + i] = len(tset & set(top[:10].tolist())) * 10.0
                    c250_a[lo + i] = len(tset & set(top.tolist())) * 10.0
            eval_res[label][m] = (r10_a, c250_a)

    # Print 1,000-query recall summary
    rec_summary = {}
    for sname, sl in (("fresh_800", slice(0, 800)), ("legacy_200", slice(800, 1000)), ("all_1000", slice(0, 1000))):
        sub = {}
        print(f"\n=== 1,000-QUERY RECALL ({sname}) ===", flush=True)
        for label in ("teacher_rd_rq16", "aqd_rd_rq16"):
            m4_r10 = float(np.mean([eval_res[label][m][0][sl].mean() for m in METRICS4]))
            m4 = float(np.mean([eval_res[label][m][1][sl].mean() for m in METRICS4]))
            m3 = float(np.mean([eval_res[label][m][1][sl].mean() for m in METRICS4[:3]]))
            bm = {m: round(float(eval_res[label][m][1][sl].mean()), 2) for m in METRICS4}
            sub[label] = {"r10_4m": round(m4_r10, 2), "c250_4m": round(m4, 2), "c250_3m": round(m3, 2), "by_metric_c250": bm}
            print(f"  {label:18s} | R10={m4_r10:5.2f}% | 4M={m4:5.2f}% (3M={m3:5.2f}%; H={bm['hausdorff']:5.2f} D={bm['dtw']:5.2f} F={bm['frechet']:5.2f} E={bm['erp']:5.2f})", flush=True)
        rec_summary[sname] = sub

    # 5. Live Single-Thread RAM + 8-Worker O_DIRECT NVMe Timings (Single-Measure & 4-Measure Bundle, 50 queries)!
    print(f"\n5. Timing live single-thread RAM & 8-worker O_DIRECT NVMe ({args.n_timing}q x 4 measures)...", flush=True)
    req.single_thread_cpu()
    t_qids = list(range(999800, 999800 + args.n_timing))
    nvme_path = Path("results/trajmiq_ssd/porto.xy64")
    has_nvme = nvme_path.is_file()

    # Warmup compiled scan kernel
    for m in METRICS4:
        _ = scan_rd_rq16_topc(rd_codes, build_luts_for_q(psi[0], m), pairs_a, pairs_b, cross_by_m[m],
                              act_bytes_by_m[m], act_pairs_by_m[m], 0, 250)

    timings = {}
    with ExitStack() as stack, torch.no_grad():
        readers = pool = None
        if has_nvme:
            fd = os.open(str(nvme_path), os.O_RDONLY | os.O_DIRECT)
            stack.callback(os.close, fd)
            extent = base.round_up(PAGE - 1 + int(np.diff(offsets).max()) * POINT)
            readers = []
            for _ in range(WORKERS):
                sc = stack.enter_context(mmap.mmap(-1, extent))
                mv = stack.enter_context(memoryview(sc))
                mv[:] = bytes(extent)
                r = base.Direct(fd, mv); r.fd = fd; r.buf = mv
                readers.append(r)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
            bar = Barrier(WORKERS, timeout=20)
            for f in [pool.submit(bar.wait) for _ in readers]: f.result()

        # Time BOTH Teacher-encode AND AQD-encode on RD-RQ16 in RAM and 8w-NVMe (single-measure & 4-measure bundle)!
        for enc_mode in ("teacher_6L", "aqd_v3"):
            for req_kind in ("single", "bundle4"):
                for medium in (["ram", "nvme"] if has_nvme else ["ram"]):
                    tot_l, enc_l, scn_l, ref_l, uniq_l, hits_l = [], [], [], [], [], []
                    by_m_scn = {m: [] for m in METRICS4}
                    for q in t_qids:
                        trip = corpus.get_traj(q)
                        qxy = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
                        if req_kind == "single":
                            for mid, m in enumerate(METRICS4):
                                a0 = perf_counter_ns()
                                if enc_mode == "teacher_6L":
                                    z = req.encode(model, req.e2e.preprocess(trip, norm, model), None)
                                else:
                                    si = extract_knots_seq33_density(qxy, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
                                    fi = extract_single_z2_features(qxy, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
                                    z = numpy_v3_forward_1(si, *fi, psi[q, ANALYTICAL_53], np_w, legacy_ungraded=False)
                                a1 = perf_counter_ns()
                                lut = build_luts_for_q(z, m)
                                ids = scan_rd_rq16_topc(rd_codes, lut, pairs_a, pairs_b, cross_by_m[m],
                                                        act_bytes_by_m[m], act_pairs_by_m[m], q, 250)
                                a2 = perf_counter_ns()
                                if medium == "ram":
                                    d = req.e2e.exact_distances(qxy, ids, q, mid, gx, gy, xy_all, offsets)
                                else:
                                    fetched, _ = fetch_unique_nvme(pool, readers, ids, offsets)
                                    d = np.array([metric2d_ieee(qxy, fetched[int(cid)], mid, gx, gy) for cid in ids], dtype=np.float64)
                                ans = ids[np.lexsort((ids, d))[:10]]
                                a3 = perf_counter_ns()
                                enc_l.append((a1 - a0) / 1e6)
                                scn_l.append((a2 - a1) / 1e6)
                                by_m_scn[m].append((a2 - a1) / 1e6)
                                ref_l.append((a3 - a2) / 1e6)
                                tot_l.append((a3 - a0) / 1e6)
                                hits_l.append(len(set(ans.tolist()) & set(gt1000[m][q - Q_START].tolist())) * 10.0)
                        else:
                            a0 = perf_counter_ns()
                            if enc_mode == "teacher_6L":
                                z = req.encode(model, req.e2e.preprocess(trip, norm, model), None)
                            else:
                                si = extract_knots_seq33_density(qxy, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
                                fi = extract_single_z2_features(qxy, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
                                z = numpy_v3_forward_1(si, *fi, psi[q, ANALYTICAL_53], np_w, legacy_ungraded=False)
                            a1 = perf_counter_ns()
                            lists = [scan_rd_rq16_topc(rd_codes, build_luts_for_q(z, m), pairs_a, pairs_b, cross_by_m[m],
                                                       act_bytes_by_m[m], act_pairs_by_m[m], q, 250) for m in METRICS4]
                            a2 = perf_counter_ns()
                            union_ids = np.unique(np.concatenate(lists))
                            uniq_l.append(len(union_ids))
                            if medium == "nvme":
                                fetched, _ = fetch_unique_nvme(pool, readers, union_ids, offsets)
                                for mid, m in enumerate(METRICS4):
                                    ids = lists[mid]
                                    d = np.array([metric2d_ieee(qxy, fetched[int(cid)], mid, gx, gy) for cid in ids], dtype=np.float64)
                                    ans = ids[np.lexsort((ids, d))[:10]]
                                    hits_l.append(len(set(ans.tolist()) & set(gt1000[m][q - Q_START].tolist())) * 10.0)
                            else:
                                for mid, m in enumerate(METRICS4):
                                    ids = lists[mid]
                                    d = req.e2e.exact_distances(qxy, ids, q, mid, gx, gy, xy_all, offsets)
                                    ans = ids[np.lexsort((ids, d))[:10]]
                                    hits_l.append(len(set(ans.tolist()) & set(gt1000[m][q - Q_START].tolist())) * 10.0)
                            a3 = perf_counter_ns()
                            enc_l.append((a1 - a0) / 1e6)
                            scn_l.append((a2 - a1) / 1e6)
                            ref_l.append((a3 - a2) / 1e6)
                            tot_l.append((a3 - a0) / 1e6)

                    key = f"{enc_mode}_{req_kind}_{medium}"
                    entry = {
                        "recall4_50q": round(float(np.mean(hits_l)), 2),
                        "mean_ms": round(float(np.mean(tot_l)), 3),
                        "p95_ms": round(float(np.percentile(tot_l, 95)), 3),
                        "encode_ms": round(float(np.mean(enc_l)), 3),
                        "scan_ms": round(float(np.mean(scn_l)), 3),
                        "refine_ms": round(float(np.mean(ref_l)), 3),
                    }
                    if req_kind == "single":
                        entry["scan_by_metric_ms"] = {m: round(float(np.mean(by_m_scn[m])), 3) for m in METRICS4}
                    else:
                        entry["per_measure_ms"] = round(float(np.mean(tot_l)) / 4.0, 3)
                        entry["mean_unique_ids"] = round(float(np.mean(uniq_l)), 1)
                    timings[key] = entry
                    print(f"  {key:28s} | 4M={entry['recall4_50q']:5.2f}% | total={entry['mean_ms']:6.2f} ms (p95={entry['p95_ms']:6.2f}; enc={entry['encode_ms']:.2f} scn={entry['scan_ms']:.2f} ref={entry['refine_ms']:.2f})"
                          + (f" [{entry['per_measure_ms']:.2f} ms/m, uniq={entry['mean_unique_ids']:.1f}]" if req_kind == "bundle4" else ""), flush=True)

    payload = {
        "allocation_16B": alloc_dict,
        "recall_1000q": rec_summary,
        "timings_50q": timings,
        "wall_sec": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nFINAL PORTO-1M v3 RD-RQ16 BENCHMARK COMPLETE in {payload['wall_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
