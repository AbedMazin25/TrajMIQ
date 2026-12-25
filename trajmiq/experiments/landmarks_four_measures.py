#!/usr/bin/env python3
"""Definitive 4-measure (Hausdorff, DTW, Frechet, ERP) 16-byte analytical
landmark adversary study across Porto-10K, T-Drive, GeoLife, and Porto-1M.

Tests Review 1 W2/Q1 ("can a 16-byte analytical landmark record augmented with
ERP gap-clamping / gap-mass / length / gap-moments beat TrajMIQ at equal storage?").

Strictly 16 uint8 bytes/trip, training-only 1D Lloyd scalar books, one shared
16-byte layout across all 4 measures per validation objective.

From the repository root: python3 -m trajmiq.experiments.landmarks_four_measures --out results/trajmiq_r7/landmarks_4m.json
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
           "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments import landmark_budget as scalar
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.landmark_labels import ids as split_ids
from trajmiq.experiments.refine_1m import SharedScan, load_gt
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.exact_bnb import metric2d_ieee

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")


@nb.njit(fastmath=False)
def compute_gap_moments(flat_xy: np.ndarray, offsets: np.ndarray, gx: float, gy: float):
    """Exact single-pass raw-vertex extensive ERP & orientation moments:
      M = sum ||a_i||_2              (1-Lipschitz in ERP, exact gap-mass)
      L = len(T)                     (raw vertex count)
      Vx, Vy = sum a_i               (1-Lipschitz in ERP, first moment)
      O = 2 F / (3 M) where F = sum_{i<j} a_i ^ a_j  (1-Lipschitz in ERP, odd under reversal!)
    """
    n = len(offsets) - 1
    out = np.empty((n, 5), dtype=np.float32)  # [M, L, Vx, Vy, O]
    for i in range(n):
        lo = offsets[i]
        hi = offsets[i + 1]
        m_sum = 0.0
        vx = 0.0
        vy = 0.0
        f_area = 0.0
        for p in range(lo, hi):
            ax = float(flat_xy[p, 0]) - gx
            ay = float(flat_xy[p, 1]) - gy
            f_area += vx * ay - vy * ax
            vx += ax
            vy += ay
            m_sum += np.sqrt(ax * ax + ay * ay)
        o_val = (2.0 * f_area) / (3.0 * m_sum) if m_sum > 1e-12 else 0.0
        out[i, 0] = np.float32(m_sum)
        out[i, 1] = np.float32(hi - lo)
        out[i, 2] = np.float32(vx)
        out[i, 3] = np.float32(vy)
        out[i, 4] = np.float32(o_val)
    return out


def fit_1d_lloyd(x_train: np.ndarray, symmetric: bool = False) -> np.ndarray:
    """1D Lloyd scalar quantizer (256 centroids), strictly on training split."""
    x = np.asarray(x_train, dtype=np.float64)
    if symmetric:
        pos = np.abs(x)
        pos = pos[pos > 1e-12]
        if len(pos) < 127:
            cpos = np.linspace(0.0, float(np.max(pos) if len(pos) else 1.0), 127, dtype=np.float64)
        else:
            qs = np.linspace(0.0, 1.0, 129)[1:-1]
            cpos = np.quantile(pos, qs)
            for _ in range(25):
                idx = np.searchsorted(0.5 * (cpos[:-1] + cpos[1:]), pos)
                for j in range(127):
                    mask = idx == j
                    if np.any(mask):
                        cpos[j] = float(np.mean(pos[mask]))
        book = np.zeros(256, dtype=np.float64)
        book[0] = 0.0
        book[1:128] = -cpos[::-1]
        book[128:255] = cpos
        book[255] = 0.0
        return np.sort(book).astype(np.float32)
    qs = np.linspace(0.0, 1.0, 258)[1:-1]
    c = np.quantile(x, qs)
    for _ in range(25):
        idx = np.searchsorted(0.5 * (c[:-1] + c[1:]), x)
        for j in range(256):
            mask = idx == j
            if np.any(mask):
                c[j] = float(np.mean(x[mask]))
    return np.sort(c).astype(np.float32)


def quantize_1d(x: np.ndarray, book: np.ndarray) -> np.ndarray:
    mids = 0.5 * (book[:-1] + book[1:])
    return np.searchsorted(mids, x).astype(np.uint8)


@nb.njit(parallel=True, fastmath=False)
def erp_exact_val_top10(flat_xy: np.ndarray, offsets: np.ndarray, qids: np.ndarray,
                        gallery_n: int, gx: float, gy: float) -> np.ndarray:
    """Compute exact binary64 ERP top-10 for validation queries against [0, gallery_n)."""
    nq = len(qids)
    out = np.empty((nq, 10), dtype=np.int64)
    for qi in nb.prange(nq):
        q = qids[qi]
        q_lo, q_hi = offsets[q], offsets[q + 1]
        qxy = flat_xy[q_lo:q_hi]
        dists = np.empty(gallery_n, dtype=np.float64)
        for j in range(gallery_n):
            if j == q:
                dists[j] = np.inf
            else:
                j_lo, j_hi = offsets[j], offsets[j + 1]
                dists[j] = metric2d_ieee(qxy, flat_xy[j_lo:j_hi], 3, gx, gy)
        # Exact top-10 with (dist, id) tie-break
        best_d = np.full(10, np.inf, dtype=np.float64)
        best_i = np.full(10, -1, dtype=np.int64)
        for j in range(gallery_n):
            d = dists[j]
            if d < best_d[9] or (d == best_d[9] and j < best_i[9]):
                pos = 9
                while pos > 0 and (d < best_d[pos - 1] or (d == best_d[pos - 1] and j < best_i[pos - 1])):
                    best_d[pos] = best_d[pos - 1]
                    best_i[pos] = best_i[pos - 1]
                    pos -= 1
                best_d[pos] = d
                best_i[pos] = j
        out[qi] = best_i
    return out


@nb.njit(fastmath=False)
def score_components_batch(
    codes: np.ndarray,         # (N, 16) uint8: [0..l-1] pivots, [l..l+3] ep, [l+4..15] extras
    dl_raw: np.ndarray,        # (l, 256) float32 |q_p - c_p|
    dl_clamp: np.ndarray,      # (l, 256) float32 |min(q_p, g_p) - min(c_p, g_p)|
    de: np.ndarray,            # (4, 256) float64 (q_e - c_e)^2
    dx: np.ndarray,            # (k_ext, 256) float64 (q_x - c_x)^2 for extras
    metric_id: int,            # 0=H, 1=DTW, 2=F, 3=ERP
    n_gallery: int,
):
    """Return 8 component rows of shape (8, n_gallery) float64:
      0: L_raw^2 (max over raw pivots + endpoints if metric!=0)
      1: P_raw   (mean d_j^2 over raw pivots)
      2: L_clmp^2 (max over ERP-clamped pivots only)
      3: P_clmp  (mean d_j^2 over ERP-clamped pivots)
      4: E^2     (endpoint term: 0 for H, ((s+e)/2)^2 for DTW/ERP, max(s,e)^2 for F)
      5: dM^2    (extra 0 if present, else 0)
      6: dL^2 or ||dV||^2 (extra 1 if k_ext==2, or extra 1+2 if k_ext==4)
      7: dO^2    (extra 3 if k_ext==4, else 0)
    """
    l = dl_raw.shape[0]
    k_ext = dx.shape[0]
    v = np.zeros((8, n_gallery), dtype=np.float64)
    for i in range(n_gallery):
        mx_r = 0.0
        ms_r = 0.0
        mx_c = 0.0
        ms_c = 0.0
        for j in range(l):
            c = codes[i, j]
            a = float(dl_raw[j, c])
            if a > mx_r:
                mx_r = a
            ms_r += a * a
            if metric_id == 3:
                ac = float(dl_clamp[j, c])
                if ac > mx_c:
                    mx_c = ac
                ms_c += ac * ac
        ep_max = 0.0
        e2 = 0.0
        if metric_id != 0:
            st = np.sqrt(de[0, codes[i, l]] + de[1, codes[i, l + 1]])
            en = np.sqrt(de[2, codes[i, l + 2]] + de[3, codes[i, l + 3]])
            ep_max = st if st > en else en
            if ep_max > mx_r:
                mx_r = ep_max
            if metric_id == 2:
                e2 = ep_max * ep_max
            else:
                avg = 0.5 * (st + en)
                e2 = avg * avg
        v[0, i] = mx_r * mx_r
        v[1, i] = ms_r / l
        if metric_id == 3:
            v[2, i] = mx_c * mx_c
            v[3, i] = ms_c / l
        v[4, i] = e2
        if k_ext >= 1:
            v[5, i] = dx[0, codes[i, l + 4]]
        if k_ext == 2:
            v[6, i] = dx[1, codes[i, l + 5]]
        elif k_ext == 4:
            v[6, i] = dx[1, codes[i, l + 5]] + dx[2, codes[i, l + 6]]
            v[7, i] = dx[3, codes[i, l + 7]]
    return v


@nb.njit(fastmath=False)
def select_top250(v: np.ndarray, qid: int, w: np.ndarray):
    n = v.shape[1]
    best_d = np.full(250, np.inf, dtype=np.float64)
    best_i = np.full(250, -1, dtype=np.int64)
    for i in range(n):
        if i == qid:
            continue
        s = (w[0] * v[0, i] + w[1] * v[1, i] + w[2] * v[2, i] + w[3] * v[3, i] +
             w[4] * v[4, i] + w[5] * v[5, i] + w[6] * v[6, i] + w[7] * v[7, i])
        if s < best_d[249] or (s == best_d[249] and i < best_i[249]):
            pos = 249
            while pos > 0 and (s < best_d[pos - 1] or (s == best_d[pos - 1] and i < best_i[pos - 1])):
                best_d[pos] = best_d[pos - 1]
                best_i[pos] = best_i[pos - 1]
                pos -= 1
            best_d[pos] = s
            best_i[pos] = i
    return best_i


def build_weight_grid(metric_id: int, k_ext: int, scales: np.ndarray) -> list[np.ndarray]:
    """Bounded, interpretable nonnegative validation grid standardized by training-scale medians."""
    # Spatial grid (matches landmark_fusion.py ANALYTIC grid + ERP clamped/unclamped)
    spatial = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.5, 0.25), (1.0, 0.25),
               (0.5, 1.0), (1.0, 1.0), (0.5, 4.0), (1.0, 4.0)]
    grid = []
    if metric_id == 0:
        # Hausdorff: pure spatial (mask endpoints & orientation; allow 0 mass)
        for t in (0.0, 0.5, 1.0):
            w = np.zeros(8, dtype=np.float64)
            w[0] = (1.0 - t) / scales[0]
            w[1] = t / scales[1]
            grid.append(w)
        return grid

    if metric_id in (1, 2):
        # DTW / Frechet: spatial + optional extras (mass/length/V/O)
        ext_mults = [(0.0, 0.0, 0.0)]
        if k_ext == 1:
            ext_mults += [(a, 0.0, 0.0) for a in (0.05, 0.25, 1.0, 4.0)]
        elif k_ext == 2:
            ext_mults += [(a, b, 0.0) for a in (0.0, 0.1, 0.5, 2.0) for b in (0.0, 0.1, 0.5, 2.0) if (a + b) > 0]
        elif k_ext == 4:
            ext_mults += [(a, b, c) for a in (0.0, 0.25, 1.0) for b in (0.0, 0.25, 1.0) for c in (0.0, 0.1, 0.5) if (a + b + c) > 0]
        # Keep grid compact by using best core spatial combos when extras > 0
        sp_core = [(0.0, 0.0), (0.5, 0.25), (1.0, 0.25), (1.0, 1.0)]
        for t, beta in spatial:
            w = np.zeros(8, dtype=np.float64)
            w[0] = (1.0 - t) / scales[0]
            w[1] = t / scales[1]
            w[4] = (t * beta) / scales[4]
            grid.append(w)
        for t, beta in sp_core:
            for em, elv, eo in ext_mults[1:]:
                w = np.zeros(8, dtype=np.float64)
                w[0] = (1.0 - t) / scales[0]
                w[1] = t / scales[1]
                w[4] = (t * beta) / scales[4]
                if k_ext >= 1:
                    w[5] = em / scales[5]
                if k_ext >= 2:
                    w[6] = elv / scales[6]
                if k_ext == 4:
                    w[7] = eo / scales[7]
                grid.append(w)
        return grid

    # ERP (metric_id == 3): test BOTH clamped (valid bound) and unclamped pivots,
    # with and without endpoints, plus standardized mass / length / V / O!
    sp_erp = [
        # (use_clamped, theta, beta_ep)
        (True, 0.0, 0.0), (True, 0.5, 0.0), (True, 1.0, 0.0), (True, 1.0, 0.25), (True, 1.0, 1.0),
        (False, 0.0, 0.0), (False, 0.5, 0.25), (False, 1.0, 0.0), (False, 1.0, 0.25), (False, 1.0, 1.0),
    ]
    if k_ext == 0:
        for clmp, t, beta in sp_erp:
            w = np.zeros(8, dtype=np.float64)
            if clmp:
                w[2] = (1.0 - t) / scales[2]
                w[3] = t / scales[3]
            else:
                w[0] = (1.0 - t) / scales[0]
                w[1] = t / scales[1]
            w[4] = beta / scales[4]
            grid.append(w)
        return grid

    ext_erp = [(0.0, 0.0, 0.0)]
    if k_ext == 1:
        ext_erp += [(a, 0.0, 0.0) for a in (0.1, 0.5, 1.0, 2.0, 4.0, 10.0, 25.0)]
    elif k_ext == 2:
        ext_erp += [(a, b, 0.0) for a in (0.0, 0.25, 1.0, 4.0, 16.0) for b in (0.0, 0.25, 1.0, 4.0) if (a + b) > 0]
    elif k_ext == 4:
        ext_erp += [(a, b, c) for a in (0.25, 1.0, 4.0, 16.0) for b in (0.0, 0.5, 2.0, 8.0) for c in (0.0, 0.25, 1.0) if (a + b + c) > 0]
    for clmp, t, beta in [(True, 1.0, 0.0), (True, 1.0, 0.25), (False, 1.0, 0.25), (False, 0.5, 0.25)]:
        for em, elv, eo in ext_erp:
            w = np.zeros(8, dtype=np.float64)
            if clmp:
                w[2] = (1.0 - t) / scales[2]
                w[3] = t / scales[3]
            else:
                w[0] = (1.0 - t) / scales[0]
                w[1] = t / scales[1]
            w[4] = beta / scales[4]
            if k_ext >= 1:
                w[5] = em / scales[5]
            if k_ext >= 2:
                w[6] = elv / scales[6]
            if k_ext == 4:
                w[7] = eo / scales[7]
            grid.append(w)
    # Also pure mass/moment arm for ERP sanity check
    if k_ext >= 1:
        w = np.zeros(8, dtype=np.float64)
        w[5] = 1.0 / scales[5]
        if k_ext >= 2:
            w[6] = 1.0 / scales[6]
        if k_ext == 4:
            w[7] = 0.25 / scales[7]
        grid.append(w)
    return grid


def run_dataset(ds: str):
    t0 = time.time()
    big = ds == "porto_1m"
    print(f"\n=== 4-MEASURE 16B ANALYTICAL LANDMARKS: {ds} ===", flush=True)
    if big:
        corpus = lm.load_raw_dataset(Path("data/porto_1m"))
        norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
        train_end = 50000
        val_ids = split_ids()[1].astype(np.int64)
        val_gallery = 999800
        test_ids = np.arange(999800, 1000000, dtype=np.int64)
        fit = json.loads(Path("results/trajmiq_r5/landmark_fit/fit.json").read_text())
        piv12 = np.asarray(fit["candidates"][fit["source"]]["pivots"], dtype=np.float32)
        lb16 = np.asarray(fit["books"], dtype=np.float32)
        lm_codes16 = np.load("results/trajmiq_r5/landmark_fit/codes.npy", allow_pickle=False)
        # TrajMIQ reference
        model, psi, _ = req.load_model("shared", norm)
        with torch.no_grad():
            q_gates = {m: model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRICS4}
        shared = SharedScan(q_gates["dtw"], psi, np.ones(128, dtype=np.float32))
        q_codes, q_books = shared.codes, shared.centers
    else:
        corpus = lm.load_raw_dataset(Path("data"), ds)
        norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 6000))
        train_end = 6000
        val_ids = np.arange(6000, 7000, dtype=np.int64)
        val_gallery = 7000
        test_ids = np.arange(7000, 10000, dtype=np.int64)
        idx = json.loads(Path(f"results/trajmiq_r4/landmarks_{ds}.json").read_text())["runs"]["ours_shared_16"]["indexes"]["shared"]
        piv12 = np.asarray(idx["pivots"], dtype=np.float32)
        lb16 = np.asarray(idx["books"], dtype=np.float32)
        flat_xy_f32 = np.ascontiguousarray(corpus.flat_xyt[:, :2], dtype=np.float32)
        raw16 = lm.raw_features(flat_xy_f32, corpus.offsets, piv12)
        lm_codes16 = lm.quantize(raw16, lb16)
        psi, q_gates, _ = eq.load_joint(ds, 2021)
        q_codes, q_books = eq.fit_pq(psi, 16, 2021)

    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    flat_xy64 = np.ascontiguousarray(corpus.flat_xyt[:, :2], dtype=np.float64)
    flat_xy32 = np.ascontiguousarray(corpus.flat_xyt[:, :2], dtype=np.float32)
    piv_gap_d = np.sqrt((piv12[:, 0].astype(np.float64) - gx) ** 2 + (piv12[:, 1].astype(np.float64) - gy) ** 2).astype(np.float32)

    # Validation & test ground truth for ALL 4 measures
    val_gt = {}
    test_gt = {}
    for m in METRICS4:
        if big:
            if m == "erp":
                print("  Computing exact binary64 ERP validation top-10 (64 val IDs vs 999,800)...", flush=True)
                val_gt[m] = erp_exact_val_top10(flat_xy64, corpus.offsets, val_ids, val_gallery, gx, gy)
            else:
                lab = json.loads(Path(f"results/trajmiq_r5/labels/{m}.json").read_text())
                assert lab["validation_ids"] == val_ids.tolist()
                val_gt[m] = np.asarray(lab["val_top10"], dtype=np.int64)
            test_gt[m] = load_gt(Path(f"data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy"))
        else:
            gt = eq.load_gt_distance_matrix(ds, m, Path("data"))
            val_gt[m] = eq.true_neighbors(gt, 6000, 7000)
            test_gt[m] = eq.true_neighbors(gt, 7000, 10000)
            del gt

    # TrajMIQ Q16 reference on all 4 measures
    trajmiq_ref = {}
    for m in METRICS4:
        w16 = q_gates[m].reshape(16, 1, 8).astype(np.float32)
        q = psi[test_ids].reshape(len(test_ids), 16, 1, 8)
        luts = np.sum((w16 * (q - q_books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        top = eq.lookup_select(q_codes, luts, int(test_ids[0]), 250)
        h10 = h50 = h250 = 0
        for i in range(len(test_ids)):
            tset = set(test_gt[m][i].tolist())
            row = top[i].tolist()
            h10 += len(tset & set(row[:10]))
            h50 += len(tset & set(row[:50]))
            h250 += len(tset & set(row[:250]))
        nq = len(test_ids)
        trajmiq_ref[m] = {"r10": h10 / (10.0 * nq) * 100.0, "c50": h50 / (10.0 * nq) * 100.0, "c250": h250 / (10.0 * nq) * 100.0}
    trajmiq_ref["macro4_r10"] = float(np.mean([trajmiq_ref[m]["r10"] for m in METRICS4]))
    trajmiq_ref["macro4_c250"] = float(np.mean([trajmiq_ref[m]["c250"] for m in METRICS4]))
    trajmiq_ref["macro3_c250"] = float(np.mean([trajmiq_ref[m]["c250"] for m in METRICS4[:3]]))
    print(f"  TrajMIQ Q16 ref: 4M R10={trajmiq_ref['macro4_r10']:.2f}% C250={trajmiq_ref['macro4_c250']:.2f}% (3M={trajmiq_ref['macro3_c250']:.2f}%, ERP={trajmiq_ref['erp']['c250']:.2f}%)", flush=True)

    # Compute raw gap moments [M, L, Vx, Vy, O] for all N trajectories + fit training-only 1D Lloyd books
    moments = compute_gap_moments(flat_xy64, corpus.offsets, gx, gy)  # (N, 5)
    m_books = [
        fit_1d_lloyd(moments[:train_end, 0], symmetric=False),  # M
        fit_1d_lloyd(moments[:train_end, 1], symmetric=False),  # L
        fit_1d_lloyd(moments[:train_end, 2], symmetric=False),  # Vx
        fit_1d_lloyd(moments[:train_end, 3], symmetric=False),  # Vy
        fit_1d_lloyd(moments[:train_end, 4], symmetric=True),   # O (symmetric odd!)
    ]
    m_codes = np.column_stack([quantize_1d(moments[:, k], m_books[k]) for k in range(5)])  # (N, 5)

    # Build the 4 strictly 16-byte analytical layouts:
    # (name, l_pivots, ext_indices_into_moments)
    layout_specs = [
        ("L16_12_4_clamped", 12, []),
        ("L16_11_4_M",       11, [0]),
        ("L16_10_4_ML",      10, [0, 1]),
        ("L16_8_4_MVVO",      8, [0, 2, 3, 4]),
    ]

    # Precompute raw query features for val and test IDs (for exact query side!)
    val_sub_offsets = None
    def query_raw(qids):
        # Compute exact raw 12 pivot mins + 4 endpoints for qids
        out = np.empty((len(qids), 16), dtype=np.float32)
        for idx_i, q in enumerate(qids):
            tr = corpus.get_traj(int(q))
            out[idx_i] = lm.encode_query(tr, piv12)
        return out

    q_val_raw16 = query_raw(val_ids)
    q_test_raw16 = query_raw(test_ids)
    # Use a deterministic 200-query subset of val_ids on 10K for fast grid search (full 1000 takes ~20s, let's use 250 on 10K and full 64 on 1M!)
    val_eval_idx = np.arange(0, len(val_ids), 4) if not big else np.arange(len(val_ids))

    layout_results = {}
    for lname, l_piv, ext_cols in layout_specs:
        k_ext = len(ext_cols)
        assert l_piv + 4 + k_ext == 16
        # Assemble strictly 16-byte gallery codes
        parts_list = [lm_codes16[:, :l_piv], lm_codes16[:, 12:16]]
        if k_ext > 0:
            parts_list.append(m_codes[:, ext_cols])
        codes = np.ascontiguousarray(np.column_stack(parts_list), dtype=np.uint8)
        assert codes.shape == (len(corpus), 16)
        ep_book = lb16[12:16].astype(np.float64)
        piv_book = lb16[:l_piv]
        piv_book_clmp = np.minimum(piv_book, piv_gap_d[:l_piv, None])
        ext_books = [m_books[c].astype(np.float64) for c in ext_cols]

        def make_luts(q16_row, q_mom_row):
            dl_raw = np.abs(piv_book - q16_row[:l_piv, None]).astype(np.float32)
            q_clmp = np.minimum(q16_row[:l_piv], piv_gap_d[:l_piv])
            dl_clmp = np.abs(piv_book_clmp - q_clmp[:, None]).astype(np.float32)
            de = (ep_book - q16_row[12:16, None].astype(np.float64)) ** 2
            if k_ext > 0:
                dx = np.empty((k_ext, 256), dtype=np.float64)
                for r, col in enumerate(ext_cols):
                    dx[r] = (ext_books[r] - float(q_mom_row[col])) ** 2
            else:
                dx = np.empty((0, 256), dtype=np.float64)
            return dl_raw, dl_clmp, de, dx

        # Validation calibration + grid selection per measure (separately for scan@10 and C250 objectives)
        chosen = {"scan": {}, "shortlist": {}}
        val_scores = {"scan": {}, "shortlist": {}}
        for mid, m in enumerate(METRICS4):
            # Estimate component scales from first 32 validation queries on gallery
            samp = [[] for _ in range(8)]
            for vi in val_eval_idx[:32]:
                q = int(val_ids[vi])
                dl_r, dl_c, de, dx = make_luts(q_val_raw16[vi], moments[q])
                comp = score_components_batch(codes, dl_r, dl_c, de, dx, mid, val_gallery)
                for c_idx in range(8):
                    med = float(np.median(comp[c_idx]))
                    if med > 1e-12:
                        samp[c_idx].append(med)
            scales = np.array([float(np.median(s)) if s else 1.0 for s in samp], dtype=np.float64)
            grid = build_weight_grid(mid, k_ext, scales)
            hits = np.zeros((len(grid), 2), dtype=np.int64)  # [r10_hits, c250_hits]
            for vi in val_eval_idx:
                q = int(val_ids[vi])
                dl_r, dl_c, de, dx = make_luts(q_val_raw16[vi], moments[q])
                comp = score_components_batch(codes, dl_r, dl_c, de, dx, mid, val_gallery)
                tset = set(val_gt[m][vi].tolist())
                for gi, w in enumerate(grid):
                    ids = select_top250(comp, q, w)
                    hits[gi, 0] += len(tset & set(ids[:10].tolist()))
                    hits[gi, 1] += len(tset & set(ids.tolist()))
            best_scan = int(max(range(len(grid)), key=lambda i: (hits[i, 0], hits[i, 1], -i)))
            best_short = int(max(range(len(grid)), key=lambda i: (hits[i, 1], hits[i, 0], -i)))
            chosen["scan"][m] = grid[best_scan]
            chosen["shortlist"][m] = grid[best_short]
            nval = len(val_eval_idx)
            val_scores["scan"][m] = {"r10": hits[best_scan, 0] / (10.0 * nval) * 100.0, "c250": hits[best_scan, 1] / (10.0 * nval) * 100.0}
            val_scores["shortlist"][m] = {"r10": hits[best_short, 0] / (10.0 * nval) * 100.0, "c250": hits[best_short, 1] / (10.0 * nval) * 100.0}

        # Evaluate frozen policies on test split
        test_res = {"scan_policy": {}, "shortlist_policy": {}}
        for obj, pkey in (("scan", "scan_policy"), ("shortlist", "shortlist_policy")):
            for mid, m in enumerate(METRICS4):
                w = chosen[obj][m]
                h10 = h50 = h250 = 0
                for ti in range(len(test_ids)):
                    q = int(test_ids[ti])
                    dl_r, dl_c, de, dx = make_luts(q_test_raw16[ti], moments[q])
                    comp = score_components_batch(codes, dl_r, dl_c, de, dx, mid, len(corpus))
                    ids = select_top250(comp, q, w)
                    tset = set(test_gt[m][ti].tolist())
                    h10 += len(tset & set(ids[:10].tolist()))
                    h50 += len(tset & set(ids[:50].tolist()))
                    h250 += len(tset & set(ids.tolist()))
                nq = len(test_ids)
                test_res[pkey][m] = {"r10": h10 / (10.0 * nq) * 100.0, "c50": h50 / (10.0 * nq) * 100.0, "c250": h250 / (10.0 * nq) * 100.0}
            test_res[pkey]["macro4_r10"] = float(np.mean([test_res[pkey][m]["r10"] for m in METRICS4]))
            test_res[pkey]["macro4_c250"] = float(np.mean([test_res[pkey][m]["c250"] for m in METRICS4]))
            test_res[pkey]["macro3_c250"] = float(np.mean([test_res[pkey][m]["c250"] for m in METRICS4[:3]]))

        layout_results[lname] = {
            "val": val_scores,
            "test": test_res,
        }
        sp = test_res["shortlist_policy"]
        sc = test_res["scan_policy"]
        print(f"  {lname:18s} | scan-pol 4M R10={sc['macro4_r10']:.2f}% (E={sc['erp']['r10']:.2f}%) | "
              f"short-pol 4M C250={sp['macro4_c250']:.2f}% (3M={sp['macro3_c250']:.2f}%, H={sp['hausdorff']['c250']:.2f}, D={sp['dtw']['c250']:.2f}, F={sp['frechet']['c250']:.2f}, E={sp['erp']['c250']:.2f})",
              flush=True)

    # Validation-selected single global 16B layout across all 4 measures
    best_scan_layout = max(layout_results, key=lambda k: np.mean([layout_results[k]["val"]["scan"][m]["r10"] for m in METRICS4]))
    best_short_layout = max(layout_results, key=lambda k: np.mean([layout_results[k]["val"]["shortlist"][m]["c250"] for m in METRICS4]))
    print(f"  --> Val-selected 4M layout: scan={best_scan_layout} (test 4M R10={layout_results[best_scan_layout]['test']['scan_policy']['macro4_r10']:.2f}% vs TrajMIQ {trajmiq_ref['macro4_r10']:.2f}%), "
          f"shortlist={best_short_layout} (test 4M C250={layout_results[best_short_layout]['test']['shortlist_policy']['macro4_c250']:.2f}% vs TrajMIQ {trajmiq_ref['macro4_c250']:.2f}%)", flush=True)
    return {
        "trajmiq_q16": trajmiq_ref,
        "layouts": layout_results,
        "val_selected_scan_layout": best_scan_layout,
        "val_selected_shortlist_layout": best_short_layout,
        "wall_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["porto", "tdrive", "geolife", "porto_1m"])
    args = ap.parse_args()
    out = {}
    for ds in args.datasets:
        out[ds] = run_dataset(ds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n4-MEASURE LANDMARK STUDY COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
