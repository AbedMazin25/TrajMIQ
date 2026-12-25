#!/usr/bin/env python3
"""Consolidated RAM + 8-Worker O_DIRECT NVMe Pareto & Multi-Measure Bundle
Benchmark on Porto-1M (Review 1 W1 & Review 2 C1).

Compares four strictly 16-byte/trip multi-measure (H, DTW, Frechet, ERP) methods:
  1. TrajMIQ-Q16     : Shared 16B plain PQ (archived legacy checkpoint)
  2. TrajMIQ-RQ2-16B : Zero-retraining fixed-16B RQ2 recode (B14+B15 2-byte RQ2, B6+B7 & B12+B13 merged)
  3. 4x OPQ4       : Same encoder, 4 separate 4-byte OPQ indices (16B total)
  4. L16_8_4_MVVO  : Our 1-Lipschitz 4-measure analytical 16B record (8 pivots + 4 ep + M,Vx,Vy,O)

Measures BOTH:
  (A) Single-measure requests across C in {0, 100, 250, 500, 875} in warm RAM & 8-worker O_DIRECT NVMe
  (B) 4-measure bundled requests (1 shared encode + deduplicated union raw fetch + per-measure rerank)
      at C=250 (plus OPQ4 C=875 and MVVO C=250/500) in RAM & 8-worker O_DIRECT NVMe!

Uses exact single-thread compute + 8 O_DIRECT I/O workers over results/trajmiq_ssd/porto.xy64.
From the repository root: python3 -m trajmiq.experiments.request_bundle --out results/trajmiq_r7/pareto_bundle.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
import random
import sys
from threading import Barrier
from time import perf_counter_ns

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import faiss
import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.budget_latency import Packed, SharedScan, lookup_select
from trajmiq.experiments.nvme_batch import PAGE, POINT, WORKERS, base
from trajmiq.experiments.landmarks_four_measures import (
    compute_gap_moments, fit_1d_lloyd, quantize_1d,
)
from trajmiq.experiments.refine_1m import load_gt
from trajmiq.core.constants import METRIC_NAME_TO_ID, METRIC_NAMES
from trajmiq.core.eval import _make_quiet_pq

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")


def fit_pq1(x_tr: np.ndarray, x_all: np.ndarray, seed: int = 2021):
    pq = _make_quiet_pq(faiss, x_tr.shape[1], 1, 8)
    pq.pq.cp.seed = int(seed)
    pq.train(np.ascontiguousarray(x_tr, dtype=np.float32))
    codes = np.empty((len(x_all), 1), dtype=np.uint8)
    for lo in range(0, len(x_all), 32768):
        codes[lo:lo + 32768] = pq.sa_encode(np.ascontiguousarray(x_all[lo:lo + 32768], dtype=np.float32))
    books = faiss.vector_to_array(pq.pq.centroids).reshape(256, x_tr.shape[1]).copy()
    return codes[:, 0], books


@nb.njit(fastmath=False)
def scan_rq2_topc(codes12: np.ndarray, luts12: np.ndarray,
                  c14_1: np.ndarray, c14_2: np.ndarray, lut14_1: np.ndarray, lut14_2: np.ndarray, dot14: np.ndarray,
                  c15_1: np.ndarray, c15_2: np.ndarray, lut15_1: np.ndarray, lut15_2: np.ndarray, dot15: np.ndarray,
                  use14: bool, use15: bool, qid: int, depth: int):
    """Exact 16-byte ADC scan for TrajMIQ-RQ2-16B:
    12 standard PQ bytes (B0..B5, B6+7, B8..B11, B12+13) + 2-stage RQ2 for B14 + 2-stage RQ2 for B15!
    Uses exact algebraic identity:
      ||w*(q - c1 - c2)||^2 = ||w*(q - c1)||^2 + (||w*c2||^2 - 2<w*q, w*c2>) + 2<w*c1, w*c2>
    Precomputing 256x256 cross-table dot14[k1,k2] = 2*w^2*<c1[k1], c2[k2]> makes RQ2 a pure table lookup!
    """
    n = codes12.shape[0]
    best_d = np.full(depth, np.inf, dtype=np.float32)
    best_i = np.full(depth, -1, dtype=np.int64)
    thresh = np.float32(np.inf)
    for i in range(n):
        if i == qid:
            continue
        s = (luts12[0, codes12[i, 0]] + luts12[1, codes12[i, 1]] + luts12[2, codes12[i, 2]] +
             luts12[3, codes12[i, 3]] + luts12[4, codes12[i, 4]] + luts12[5, codes12[i, 5]] +
             luts12[6, codes12[i, 6]] + luts12[7, codes12[i, 7]] + luts12[8, codes12[i, 8]] +
             luts12[9, codes12[i, 9]] + luts12[10, codes12[i, 10]] + luts12[11, codes12[i, 11]])
        if use14:
            k1 = c14_1[i]; k2 = c14_2[i]
            s += lut14_1[k1] + lut14_2[k2] + dot14[k1, k2]
        if use15:
            k1 = c15_1[i]; k2 = c15_2[i]
            s += lut15_1[k1] + lut15_2[k2] + dot15[k1, k2]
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


@nb.njit(fastmath=False)
def scan_mvvo_topc(codes: np.ndarray, dl_r: np.ndarray, dl_c: np.ndarray,
                   de: np.ndarray, dx: np.ndarray, w: np.ndarray,
                   mid: int, qid: int, depth: int):
    """Fast specialized 16-byte scan for L16_8_4_MVVO (8 pivots + 4 ep + M,Vx,Vy,O)."""
    n = codes.shape[0]
    best_d = np.full(depth, np.inf, dtype=np.float64)
    best_i = np.full(depth, -1, dtype=np.int64)
    thresh = np.inf
    use_r = (w[0] > 0.0) or (w[1] > 0.0)
    use_c = (w[2] > 0.0) or (w[3] > 0.0)
    use_e = (w[0] > 0.0 and mid != 0) or (w[4] > 0.0)
    w0, w1, w2, w3, w4, w5, w6, w7 = w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]
    for i in range(n):
        if i == qid:
            continue
        s = 0.0
        if use_r:
            mx = 0.0; ms = 0.0
            for j in range(8):
                a = float(dl_r[j, codes[i, j]])
                if a > mx: mx = a
                ms += a * a
            if use_e:
                st = np.sqrt(de[0, codes[i, 8]] + de[1, codes[i, 9]])
                en = np.sqrt(de[2, codes[i, 10]] + de[3, codes[i, 11]])
                epm = st if st > en else en
                if epm > mx: mx = epm
                e2 = (epm * epm) if mid == 2 else (0.25 * (st + en) * (st + en))
                s += w4 * e2
            s += w0 * (mx * mx) + w1 * (ms * 0.125)
        elif use_c:
            mx = 0.0; ms = 0.0
            for j in range(8):
                a = float(dl_c[j, codes[i, j]])
                if a > mx: mx = a
                ms += a * a
            s += w2 * (mx * mx) + w3 * (ms * 0.125)
            if w4 > 0.0:
                st = np.sqrt(de[0, codes[i, 8]] + de[1, codes[i, 9]])
                en = np.sqrt(de[2, codes[i, 10]] + de[3, codes[i, 11]])
                s += w4 * (0.25 * (st + en) * (st + en))
        if w5 > 0.0:
            s += w5 * dx[0, codes[i, 12]]
        if w6 > 0.0:
            s += w6 * (dx[1, codes[i, 13]] + dx[2, codes[i, 14]])
        if w7 > 0.0:
            s += w7 * dx[3, codes[i, 15]]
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


def fetch_unique_nvme(pool, readers, unique_ids: np.ndarray, offsets: np.ndarray):
    """Fetch a deduplicated set of trajectory IDs ONCE from NVMe using 8 parallel O_DIRECT workers."""
    n = len(unique_ids)
    # Partition unique_ids evenly across the 8 workers
    chunks = np.array_split(unique_ids, len(readers))

    def read_chunk(reader, ids_chunk):
        out = {}
        aligned_bytes = 0
        for tid in ids_chunk:
            t = int(tid)
            lo = int(offsets[t]) * POINT
            hi = int(offsets[t + 1]) * POINT
            aln_lo = (lo // PAGE) * PAGE
            aln_hi = ((hi + PAGE - 1) // PAGE) * PAGE
            nbytes = aln_hi - aln_lo
            raw_b = os.pread(reader.fd, nbytes, aln_lo) if not hasattr(reader, "read") else None
            if raw_b is None:
                # Use Direct reader's aligned pread into mmap buffer
                buf = reader.buf
                got = os.preadv(reader.fd, [buf[:nbytes]], aln_lo)
                arr = np.frombuffer(buf[lo - aln_lo:hi - aln_lo], dtype=np.float64).copy().reshape(-1, 2)
            else:
                arr = np.frombuffer(raw_b[lo - aln_lo:hi - aln_lo], dtype=np.float64).copy().reshape(-1, 2)
            out[t] = arr
            aligned_bytes += nbytes
        return out, aligned_bytes

    futs = [pool.submit(read_chunk, readers[i], chunks[i]) for i in range(len(readers)) if len(chunks[i]) > 0]
    merged = {}
    total_bytes = 0
    for f in futs:
        d, b = f.result()
        merged.update(d)
        total_bytes += b
    return merged, total_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-queries", type=int, default=50)
    args = ap.parse_args()

    threads = req.single_thread_cpu()
    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    model, psi, _ = req.load_model("shared", norm)
    with torch.no_grad():
        gates = {m: model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRICS4}
    xy_all, offsets = corpus.slice_xy_packed()
    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    gts = {m: load_gt(Path(f"data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy")) for m in METRICS4}

    # Build all 4 strictly 16-byte/trip indices:
    print("Building 16-byte indices (Q16, RQ2-16B, 4xOPQ4, L16_8_4_MVVO)...", flush=True)
    # 1) TrajMIQ-Q16
    shared_idx = {m: SharedScan(gates[m], psi, np.ones(128, dtype=np.float32)) for m in METRICS4}
    q_codes = shared_idx["dtw"].codes
    q_books = shared_idx["dtw"].centers  # (16, 256, 8)

    # 2) TrajMIQ-RQ2-16B (exact 16B: B0..B5 [6B], B6+7 [1B], B8..B11 [4B], B12+13 [1B], B14 RQ2 [2B], B15 RQ2 [2B])
    c_b67, bk_b67 = fit_pq1(psi[:50000, 48:64], psi[:, 48:64], 2021)
    c_b1213, bk_b1213 = fit_pq1(psi[:50000, 96:112], psi[:, 96:112], 2021)
    b14_res = psi[:, 112:120] - q_books[14][q_codes[:, 14]]
    c14_2, bk14_2 = fit_pq1(b14_res[:50000], b14_res, 2021)
    b15_res = psi[:, 120:128] - q_books[15][q_codes[:, 15]]
    c15_2, bk15_2 = fit_pq1(b15_res[:50000], b15_res, 2021)
    rq_codes12 = np.ascontiguousarray(np.column_stack([
        q_codes[:, 0:6], c_b67[:, None], q_codes[:, 8:12], c_b1213[:, None]
    ]), dtype=np.uint8)  # 12 bytes
    c14_1 = np.ascontiguousarray(q_codes[:, 14], dtype=np.uint8)
    c15_1 = np.ascontiguousarray(q_codes[:, 15], dtype=np.uint8)
    # Precompute 256x256 RQ2 cross-tables per measure: 2 * <w*c1, w*c2> (only 256 KiB per measure!)
    rq_dot14, rq_dot15 = {}, {}
    for m in METRICS4:
        g14 = gates[m][112:120].astype(np.float32)
        g15 = gates[m][120:128].astype(np.float32)
        rq_dot14[m] = np.ascontiguousarray(2.0 * ((q_books[14] * g14[None, :]) @ (bk14_2 * g14[None, :]).T), dtype=np.float32)
        rq_dot15[m] = np.ascontiguousarray(2.0 * ((q_books[15] * g15[None, :]) @ (bk15_2 * g15[None, :]).T), dtype=np.float32)

    # 3) 4x OPQ4 (same encoder, 4B/measure = 16B total)
    opq4_idx = {m: Packed(psi * gates[m], np.flatnonzero(gates[m] > 0), True) for m in METRICS4}

    # 4) L16_8_4_MVVO (8 pivots + 4 endpoints + M,Vx,Vy,O = 16B total)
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
    # Load frozen validation-selected MVVO shortlist weights from our just-completed landmarks_4m_porto1m.json!
    # Recompute exact standardized weights from train scales (zero test leakage: uses first 32 val IDs only)
    from trajmiq.experiments.landmark_labels import ids as split_ids
    from trajmiq.experiments.landmarks_four_measures import score_components_batch, select_top250, build_weight_grid, erp_exact_val_top10
    val_ids = split_ids()[1].astype(np.int64)
    val_gt = {}
    for m in METRICS4:
        if m == "erp":
            val_gt[m] = erp_exact_val_top10(xy_all, offsets, val_ids, 999800, gx, gy)
        else:
            val_gt[m] = np.asarray(json.loads(Path(f"results/trajmiq_r5/labels/{m}.json").read_text())["val_top10"], dtype=np.int64)
    mvvo_w = {}
    for mid, m in enumerate(METRICS4):
        samp = [[] for _ in range(8)]
        for vi in range(32):
            q = int(val_ids[vi])
            tr = corpus.get_traj(q)
            x12 = lm.encode_query(tr, piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[q]
            dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            comp = score_components_batch(mvvo_codes, dl_r, dl_c, de, dx, mid, 999800)
            for ci in range(8):
                med = float(np.median(comp[ci]))
                if med > 1e-12: samp[ci].append(med)
        scales = np.array([float(np.median(s)) if s else 1.0 for s in samp], dtype=np.float64)
        grid = build_weight_grid(mid, 4, scales)
        hits = np.zeros((len(grid), 2), dtype=np.int64)
        for vi in range(len(val_ids)):
            q = int(val_ids[vi])
            tr = corpus.get_traj(q)
            x12 = lm.encode_query(tr, piv8)
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            qm = moments[q]
            dx = np.stack([(ext_books4[r] - float(qm[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            comp = score_components_batch(mvvo_codes, dl_r, dl_c, de, dx, mid, 999800)
            tset = set(val_gt[m][vi].tolist())
            for gi, w in enumerate(grid):
                ids = select_top250(comp, q, w)
                hits[gi, 0] += len(tset & set(ids[:10].tolist()))
                hits[gi, 1] += len(tset & set(ids.tolist()))
        best_i = int(max(range(len(grid)), key=lambda i: (hits[i, 1], hits[i, 0], -i)))
        mvvo_w[m] = grid[best_i]

    def encode_mvvo_single(trip):
        x12 = lm.encode_query(trip, piv8)
        xy_t = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
        off_t = np.array([0, len(xy_t)], dtype=np.int64)
        mom = compute_gap_moments(xy_t, off_t, gx, gy)[0]
        return x12, mom

    def scan_method(method, m, mid, q, z, mvvo_feat, depth):
        if depth == 0:
            depth = 10
        if method == "trajmiq_q16":
            db = shared_idx[m]
            lut = np.sum(db.w2 * (z.reshape(16, 1, 8) - db.centers) ** 2, axis=-1)[None, :, :]
            return lookup_select(db.codes, lut, q, depth)[0]
        elif method == "trajmiq_rq2":
            g = gates[m].reshape(16, 8).astype(np.float32)
            luts12 = np.empty((12, 256), dtype=np.float32)
            # B0..B5
            for b in range(6):
                gb = g[b]
                if np.max(np.abs(gb)) < 1e-8:
                    luts12[b] = 0.0
                else:
                    luts12[b] = np.sum((gb * (z[b * 8:(b + 1) * 8][None, :] - q_books[b])) ** 2, axis=-1)
            # B6+B7 merged
            g67 = np.concatenate([g[6], g[7]])
            luts12[6] = 0.0 if np.max(np.abs(g67)) < 1e-8 else np.sum((g67 * (z[48:64][None, :] - bk_b67)) ** 2, axis=-1)
            # B8..B11
            for idx_j, b in enumerate((8, 9, 10, 11)):
                gb = g[b]
                luts12[7 + idx_j] = 0.0 if np.max(np.abs(gb)) < 1e-8 else np.sum((gb * (z[b * 8:(b + 1) * 8][None, :] - q_books[b])) ** 2, axis=-1)
            # B12+B13 merged
            g1213 = np.concatenate([g[12], g[13]])
            luts12[11] = 0.0 if np.max(np.abs(g1213)) < 1e-8 else np.sum((g1213 * (z[96:112][None, :] - bk_b1213)) ** 2, axis=-1)
            # B14 RQ2
            g14 = g[14]; use14 = bool(np.max(np.abs(g14)) >= 1e-8)
            if use14:
                zq14 = z[112:120] * g14
                c1w = q_books[14] * g14[None, :]
                c2w = bk14_2 * g14[None, :]
                lut14_1 = np.sum((zq14[None, :] - c1w) ** 2, axis=-1, dtype=np.float32)
                lut14_2 = (np.sum(c2w * c2w, axis=-1) - 2.0 * (c2w @ zq14)).astype(np.float32)
            else:
                lut14_1 = np.zeros(256, dtype=np.float32); lut14_2 = np.zeros(256, dtype=np.float32)
            # B15 RQ2
            g15 = g[15]; use15 = bool(np.max(np.abs(g15)) >= 1e-8)
            if use15:
                zq15 = z[120:128] * g15
                c1w = q_books[15] * g15[None, :]
                c2w = bk15_2 * g15[None, :]
                lut15_1 = np.sum((zq15[None, :] - c1w) ** 2, axis=-1, dtype=np.float32)
                lut15_2 = (np.sum(c2w * c2w, axis=-1) - 2.0 * (c2w @ zq15)).astype(np.float32)
            else:
                lut15_1 = np.zeros(256, dtype=np.float32); lut15_2 = np.zeros(256, dtype=np.float32)
            return scan_rq2_topc(rq_codes12, luts12, c14_1, c14_2, lut14_1, lut14_2, rq_dot14[m],
                                 c15_1, c15_2, lut15_1, lut15_2, rq_dot15[m], use14, use15, q, depth)
        elif method == "opq4":
            db = opq4_idx[m]
            lut = db.lookup(z * gates[m])
            return lookup_select(db.codes, lut, q, depth)[0]
        elif method == "mvvo16":
            x12, mom = mvvo_feat
            dl_r = np.abs(piv_book8 - x12[:8, None]).astype(np.float32)
            dl_c = np.abs(piv_book8_c - np.minimum(x12[:8], piv_gap_d)[:, None]).astype(np.float32)
            de = (ep_book4 - x12[8:12, None].astype(np.float64)) ** 2
            dx = np.stack([(ext_books4[r] - float(mom[[0, 2, 3, 4][r]])) ** 2 for r in range(4)], axis=0)
            return scan_mvvo_topc(mvvo_codes, dl_r, dl_c, de, dx, mvvo_w[m], mid, q, depth)
        raise ValueError(method)

    # Open 8-worker O_DIRECT NVMe reader over results/trajmiq_ssd/porto.xy64
    nvme_path = Path("results/trajmiq_ssd/porto.xy64")
    has_nvme = nvme_path.is_file()
    qids = list(range(999800, 999800 + args.n_queries))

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
                r = base.Direct(fd, mv)
                r.fd = fd
                r.buf = mv
                readers.append(r)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
            bar = Barrier(WORKERS, timeout=20)
            for f in [pool.submit(bar.wait) for _ in readers]:
                f.result()

        # Warmup JIT on query 0
        tr0 = corpus.get_traj(0)
        z0 = req.encode(model, req.e2e.preprocess(tr0, norm, model), None)
        mv0 = encode_mvvo_single(tr0)
        for meth in ("trajmiq_q16", "trajmiq_rq2", "opq4", "mvvo16"):
            for mid, m in enumerate(METRICS4):
                _ = scan_method(meth, m, mid, 0, z0, mv0, 250)

        # (A) Single-measure Pareto points (RAM & NVMe) on args.n_queries test IDs
        single_points = [
            ("trajmiq_q16", 0), ("trajmiq_q16", 250),
            ("trajmiq_rq2", 0), ("trajmiq_rq2", 250), ("trajmiq_rq2", 500),
            ("opq4", 250), ("opq4", 875),
            ("mvvo16", 0), ("mvvo16", 250), ("mvvo16", 500),
        ]
        # (B) 4-Measure Bundled Requests (RAM & NVMe): 1 encode + deduplicated union raw fetch!
        bundle_points = [
            ("trajmiq_q16", 250), ("trajmiq_rq2", 250), ("opq4", 250), ("opq4", 875), ("mvvo16", 250), ("mvvo16", 500),
        ]

        out_single = {}
        print(f"\n=== (A) SINGLE-MEASURE 4M PARETO ({args.n_queries}q x 4 measures, RAM & 8w-NVMe) ===", flush=True)
        for meth, depth in single_points:
            for mode in (["ram", "nvme"] if (has_nvme and depth > 0) else ["ram"]):
                tot_ms, enc_ms, scn_ms, ref_ms, hits_list = [], [], [], [], []
                by_m_hits = {m: [] for m in METRICS4}
                bytes_read = []
                for q in qids:
                    trip = corpus.get_traj(q)
                    qxy = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
                    for mid, m in enumerate(METRICS4):
                        t0 = perf_counter_ns()
                        z = req.encode(model, req.e2e.preprocess(trip, norm, model), None) if meth != "mvvo16" else None
                        mv = encode_mvvo_single(trip) if meth == "mvvo16" else None
                        t1 = perf_counter_ns()
                        ids = scan_method(meth, m, mid, q, z, mv, depth)
                        t2 = perf_counter_ns()
                        if depth == 0:
                            ans = ids[:10]
                            b_rd = 0
                        elif mode == "ram":
                            d = req.e2e.exact_distances(qxy, ids, q, mid, gx, gy, xy_all, offsets)
                            ans = ids[np.lexsort((ids, d))[:10]]
                            b_rd = 0
                        else:
                            fetched, b_rd = fetch_unique_nvme(pool, readers, ids, offsets)
                            from trajmiq.core.exact_bnb import metric2d_ieee
                            d = np.array([metric2d_ieee(qxy, fetched[int(cid)], mid, gx, gy) for cid in ids], dtype=np.float64)
                            ans = ids[np.lexsort((ids, d))[:10]]
                        t3 = perf_counter_ns()
                        h = len(set(ans.tolist()) & set(gts[m][q - 999800].tolist())) * 10.0
                        by_m_hits[m].append(h)
                        hits_list.append(h)
                        enc_ms.append((t1 - t0) / 1e6)
                        scn_ms.append((t2 - t1) / 1e6)
                        ref_ms.append((t3 - t2) / 1e6)
                        tot_ms.append((t3 - t0) / 1e6)
                        bytes_read.append(b_rd)
                key = f"{meth}_C{depth}_{mode}"
                out_single[key] = {
                    "recall4": round(float(np.mean(hits_list)), 2),
                    "recall3": round(float(np.mean([np.mean(by_m_hits[m]) for m in METRICS4[:3]])), 2),
                    "by_metric": {m: round(float(np.mean(by_m_hits[m])), 2) for m in METRICS4},
                    "mean_ms": round(float(np.mean(tot_ms)), 3),
                    "p95_ms": round(float(np.percentile(tot_ms, 95)), 3),
                    "encode_ms": round(float(np.mean(enc_ms)), 3),
                    "scan_ms": round(float(np.mean(scn_ms)), 3),
                    "refine_ms": round(float(np.mean(ref_ms)), 3),
                    "aligned_kib": round(float(np.mean(bytes_read)) / 1024.0, 1),
                }
                v = out_single[key]
                print(f"  {key:24s} | 4M={v['recall4']:5.2f}% (3M={v['recall3']:5.2f}%, E={v['by_metric']['erp']:5.2f}%) | "
                      f"total={v['mean_ms']:6.2f} ms (p95={v['p95_ms']:6.2f}; enc={v['encode_ms']:.2f} scn={v['scan_ms']:.2f} ref={v['refine_ms']:.2f})", flush=True)

        out_bundle = {}
        print(f"\n=== (B) 4-MEASURE BUNDLED REQUESTS ({args.n_queries}q, 1 shared encode + union fetch, RAM & 8w-NVMe) ===", flush=True)
        for meth, depth in bundle_points:
            for mode in (["ram", "nvme"] if has_nvme else ["ram"]):
                tot_ms, enc_ms, scn_ms, fetch_ms, rerank_ms = [], [], [], [], []
                uniq_counts, bytes_read, hits_list = [], [], []
                for q in qids:
                    trip = corpus.get_traj(q)
                    qxy = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
                    t0 = perf_counter_ns()
                    # 1 SHARED ENCODE FOR ALL 4 MEASURES!
                    z = req.encode(model, req.e2e.preprocess(trip, norm, model), None) if meth != "mvvo16" else None
                    mv = encode_mvvo_single(trip) if meth == "mvvo16" else None
                    t1 = perf_counter_ns()
                    lists = [scan_method(meth, m, mid, q, z, mv, depth) for mid, m in enumerate(METRICS4)]
                    t2 = perf_counter_ns()
                    union_ids = np.unique(np.concatenate(lists))
                    uniq_counts.append(len(union_ids))
                    if mode == "nvme":
                        fetched, b_rd = fetch_unique_nvme(pool, readers, union_ids, offsets)
                        t2b = perf_counter_ns()
                        from trajmiq.core.exact_bnb import metric2d_ieee
                        for mid, m in enumerate(METRICS4):
                            ids = lists[mid]
                            d = np.array([metric2d_ieee(qxy, fetched[int(cid)], mid, gx, gy) for cid in ids], dtype=np.float64)
                            ans = ids[np.lexsort((ids, d))[:10]]
                            hits_list.append(len(set(ans.tolist()) & set(gts[m][q - 999800].tolist())) * 10.0)
                        t3 = perf_counter_ns()
                    else:
                        b_rd = 0
                        t2b = t2
                        for mid, m in enumerate(METRICS4):
                            ids = lists[mid]
                            d = req.e2e.exact_distances(qxy, ids, q, mid, gx, gy, xy_all, offsets)
                            ans = ids[np.lexsort((ids, d))[:10]]
                            hits_list.append(len(set(ans.tolist()) & set(gts[m][q - 999800].tolist())) * 10.0)
                        t3 = perf_counter_ns()
                    enc_ms.append((t1 - t0) / 1e6)
                    scn_ms.append((t2 - t1) / 1e6)
                    fetch_ms.append((t2b - t2) / 1e6)
                    rerank_ms.append((t3 - t2b) / 1e6)
                    tot_ms.append((t3 - t0) / 1e6)
                    bytes_read.append(b_rd)
                key = f"bundle4_{meth}_C{depth}_{mode}"
                out_bundle[key] = {
                    "recall4": round(float(np.mean(hits_list)), 2),
                    "bundle_total_ms": round(float(np.mean(tot_ms)), 3),
                    "per_measure_ms": round(float(np.mean(tot_ms)) / 4.0, 3),
                    "p95_bundle_ms": round(float(np.percentile(tot_ms, 95)), 3),
                    "encode_ms": round(float(np.mean(enc_ms)), 3),
                    "scan4_ms": round(float(np.mean(scn_ms)), 3),
                    "nvme_union_fetch_ms": round(float(np.mean(fetch_ms)), 3),
                    "rerank4_ms": round(float(np.mean(rerank_ms)), 3),
                    "mean_unique_ids": round(float(np.mean(uniq_counts)), 1),
                    "dedup_savings_pct": round((1.0 - float(np.mean(uniq_counts)) / (4.0 * depth)) * 100.0, 1),
                    "aligned_kib": round(float(np.mean(bytes_read)) / 1024.0, 1),
                }
                v = out_bundle[key]
                print(f"  {key:30s} | 4M={v['recall4']:5.2f}% | bundle={v['bundle_total_ms']:6.2f} ms ({v['per_measure_ms']:5.2f} ms/m) | "
                      f"uniq={v['mean_unique_ids']:5.1f}/{4*depth} (-{v['dedup_savings_pct']:4.1f}%) | "
                      f"enc={v['encode_ms']:.2f} scn4={v['scan4_ms']:.2f} fetch={v['nvme_union_fetch_ms']:.2f} rerank4={v['rerank4_ms']:.2f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"n_queries": args.n_queries, "single": out_single, "bundle4": out_bundle}, indent=2) + "\n")
    print(f"\nPARETO & BUNDLE BENCHMARK COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
