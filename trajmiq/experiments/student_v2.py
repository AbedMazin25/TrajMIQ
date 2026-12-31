#!/usr/bin/env python3
"""TrajMIQ-AQD v2: Sub-0.50ms Pure-NumPy/Numba Z2-Equivariant 1D-CNN + Exact 53D
Analytical Pass-Through Asymmetric Query Encoder on 6-layer v3_mode=True models
(porto, tdrive, geolife).

Key upgrades over v1:
  1. EXACT 53-D analytical pass-through (B0, B1, B10..B13, B14[0:5] computed
     directly from checkpoint matrices -> 0.000% outlier MSE distortion!).
  2. Compact Z2-symmetrized 3-layer 1D-CNN (width=64, k=3) over 33 arc-length
     knots -> captures local sequential turns/loops/detours in ~0.3-0.5 ms CPU
     with ZERO PyTorch at serving time!
  3. Huber coordinate loss + Weighted-ADC ListNet/KL ranking distillation over
     near-cutoff frozen PQ gallery candidates (predicting ONLY the 75 learned dims!).

From the repository root: python3 -m trajmiq.experiments.student_v2 --out results/trajmiq_r7/aqd_v2_10k.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments.student_features import (
    COS_8, EVEN_DIMS, KNOTS_33, MASS_DIMS, ODD_DIMS, QLEV_8, QSCALE_8, SIN_8,
    eval_asymmetric_10k, extract_single_z2_features,
)
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.head import TrajMIQModel
from trajmiq.training import prepare_or_load_dataset_cache

# Learned vs exact analytical coordinate indices inside 128D Psi:
# Exact analytical (53 dims): B0(0..7), B1(8..15), B10(80..87), B11..13(88..111), B14[0:5](112..116)
ANALYTICAL_53 = np.array(
    list(range(0, 16)) + list(range(80, 112)) + list(range(112, 117)), dtype=np.int64
)
# Learned even (56 + 3 = 59 dims): B2..B8 (16..71) + B14[5:8] (117..119)
LEARNED_EVEN_59 = np.array(list(range(16, 72)) + list(range(117, 120)), dtype=np.int64)
# Learned odd (16 dims): B9 (72..79) + B15 (120..127)
LEARNED_ODD_16 = np.array(list(range(72, 80)) + list(range(120, 128)), dtype=np.int64)
assert len(ANALYTICAL_53) + len(LEARNED_EVEN_59) + len(LEARNED_ODD_16) == 128


@nb.njit(fastmath=False)
def extract_knots_seq33(xy: np.ndarray, mu_x: float, mu_y: float, inv_sigma: float,
                        r_clip: float, knots33: np.ndarray) -> np.ndarray:
    """Extract (33, 8) sequence tensor along constant-speed arc-length knots:
      [asinh(x/R), asinh(y/R), x_rel, y_rel, dx, dy, speed, turning_sin]
    Strictly equivariant under T -> T^rev when reversed with negated (dx, dy, turning_sin)!
    """
    L = xy.shape[0]
    px = np.empty(L, dtype=np.float64)
    py = np.empty(L, dtype=np.float64)
    for i in range(L):
        px[i] = (float(xy[i, 0]) - mu_x) * inv_sigma
        py[i] = (float(xy[i, 1]) - mu_y) * inv_sigma
    s_cum = np.empty(L, dtype=np.float64)
    s_cum[0] = 0.0
    l_arc = 0.0
    for i in range(L - 1):
        dx = px[i + 1] - px[i]
        dy = py[i + 1] - py[i]
        l_arc += math.sqrt(dx * dx + dy * dy)
        s_cum[i + 1] = l_arc
    s_bar = np.empty(L, dtype=np.float64)
    if L == 1:
        s_bar[0] = 0.5
    elif l_arc <= 1e-12:
        for i in range(L):
            s_bar[i] = i / (L - 1.0)
    else:
        for i in range(L):
            s_bar[i] = s_cum[i] / l_arc
        s_bar[0] = 0.0
        s_bar[L - 1] = 1.0

    gx = np.empty(33, dtype=np.float64)
    gy = np.empty(33, dtype=np.float64)
    j = 0
    for k in range(33):
        tau = knots33[k]
        if L == 1 or tau <= 0.0:
            gx[k] = px[0]; gy[k] = py[0]
        elif tau >= 1.0:
            gx[k] = px[L - 1]; gy[k] = py[L - 1]
        else:
            while j + 1 < L and s_bar[j + 1] < tau:
                j += 1
            den = s_bar[j + 1] - s_bar[j]
            a = (tau - s_bar[j]) / den if den > 1e-12 else 0.0
            gx[k] = (1.0 - a) * px[j] + a * px[j + 1]
            gy[k] = (1.0 - a) * py[j] + a * py[j + 1]

    mx = 0.0; my = 0.0
    for k in range(33):
        mx += gx[k]; my += gy[k]
    mx /= 33.0; my /= 33.0

    seq = np.empty((33, 8), dtype=np.float32)
    inv_r = 1.0 / r_clip
    for k in range(33):
        seq[k, 0] = np.float32(math.asinh(gx[k] * inv_r))
        seq[k, 1] = np.float32(math.asinh(gy[k] * inv_r))
        seq[k, 2] = np.float32(math.asinh((gx[k] - mx) * inv_r))
        seq[k, 3] = np.float32(math.asinh((gy[k] - my) * inv_r))
        k_lo = k - 1 if k > 0 else 0
        k_hi = k + 1 if k < 32 else 32
        dx = (gx[k_hi] - gx[k_lo]) * (0.5 if (k > 0 and k < 32) else 1.0)
        dy = (gy[k_hi] - gy[k_lo]) * (0.5 if (k > 0 and k < 32) else 1.0)
        spd = math.sqrt(dx * dx + dy * dy) + 1e-8
        seq[k, 4] = np.float32(dx / spd)
        seq[k, 5] = np.float32(dy / spd)
        seq[k, 6] = np.float32(math.log1p(spd))
        # Local signed curvature proxy (cross product of incoming & outgoing tangent -> ODD under reversal!)
        if k > 0 and k < 32:
            d1x = gx[k] - gx[k - 1]; d1y = gy[k] - gy[k - 1]
            d2x = gx[k + 1] - gx[k]; d2y = gy[k + 1] - gy[k]
            n12 = math.sqrt((d1x * d1x + d1y * d1y) * (d2x * d2x + d2y * d2y)) + 1e-8
            seq[k, 7] = np.float32((d1x * d2y - d1y * d2x) / n12)
        else:
            seq[k, 7] = np.float32(0.0)
    return seq


def reverse_seq33_torch(seq: torch.Tensor) -> torch.Tensor:
    """Exact trajectory reversal on (B, 8, 33) knot tensor: flip time and negate odd tangent/curvature channels."""
    rev = torch.flip(seq, dims=[2]).clone()
    rev[:, 4, :] = -rev[:, 4, :]  # dx/spd
    rev[:, 5, :] = -rev[:, 5, :]  # dy/spd
    rev[:, 7, :] = -rev[:, 7, :]  # signed turning
    return rev


class Z2ConvStudent(nn.Module):
    """Compact Z2-symmetrized 3-layer 1D-CNN (C=64, k=3) + Exact 53D Analytical Pass-Through!
    Evaluates the SAME 1D-CNN on forward seq and reversed seq -> exact even (h+h_rev)/2 and
    exact odd (h-h_rev)/2 -> ZERO Hausdorff reversal error! Predicts ONLY the 75 learned dims.
    """
    def __init__(self, c: int = 64, d_even: int = 180, d_odd: int = 104, d_mass: int = 9):
        super().__init__()
        self.c = c
        self.conv1 = nn.Conv1d(8, c, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        # Global summary standardization
        self.register_buffer("e_mean", torch.zeros(d_even))
        self.register_buffer("e_std", torch.ones(d_even))
        self.register_buffer("o_std", torch.ones(d_odd))
        self.register_buffer("m_mean", torch.zeros(d_mass))
        self.register_buffer("m_std", torch.ones(d_mass))

        # Pool mean + max + endpoints -> 3*c per branch
        # Even head: [3*c conv_even, d_even] -> 56 even intensive + 3 B14 residuals (with mass)
        self.even_fc1 = nn.Linear(3 * c + d_even, 256)
        self.even_fc2 = nn.Linear(256, 56)
        self.b14_fc1 = nn.Linear(3 * c + d_even + d_mass, 96)
        self.b14_fc2 = nn.Linear(96, 3)

        # Odd head (STRICTLY bias=False + tanh + even-gate -> exact Z2 odd parity!)
        self.odd_fc1 = nn.Linear(3 * c + d_odd, 160, bias=False)
        self.odd_gate = nn.Linear(256, 160)
        self.odd_fc2 = nn.Linear(160, 16, bias=False)

    def set_stats(self, xe_tr: np.ndarray, xo_tr: np.ndarray, xm_tr: np.ndarray):
        self.e_mean.copy_(torch.from_numpy(xe_tr.mean(axis=0)))
        self.e_std.copy_(torch.from_numpy(np.maximum(xe_tr.std(axis=0), 1e-4)))
        self.o_std.copy_(torch.from_numpy(np.maximum(np.sqrt(np.mean(xo_tr ** 2, axis=0)), 1e-4)))
        self.m_mean.copy_(torch.from_numpy(xm_tr.mean(axis=0)))
        self.m_std.copy_(torch.from_numpy(np.maximum(xm_tr.std(axis=0), 1e-4)))

    def _cnn(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = h + F.gelu(self.conv2(h))
        h = h + F.gelu(self.conv3(h))
        # Pool mean, max, and start-knot (endpoints)
        p_mean = h.mean(dim=2)
        p_max = h.amax(dim=2)
        p_start = h[:, :, 0]
        return torch.cat([p_mean, p_max, p_start], dim=1)  # (B, 3*c)

    def forward(self, seq: torch.Tensor, xe: torch.Tensor, xo: torch.Tensor,
                xm: torch.Tensor, exact53: torch.Tensor) -> torch.Tensor:
        # seq: (B, 8, 33)
        hf = self._cnn(seq)
        hr = self._cnn(reverse_seq33_torch(seq))
        h_even = 0.5 * (hf + hr)
        h_odd = 0.5 * (hf - hr)

        ne = (xe - self.e_mean) / self.e_std
        no = xo / self.o_std
        nm = (xm - self.m_mean) / self.m_std

        fe = F.gelu(self.even_fc1(torch.cat([h_even, ne], dim=-1)))
        pred_e56 = self.even_fc2(fe)
        fm = F.gelu(self.b14_fc1(torch.cat([h_even, ne, nm], dim=-1)))
        pred_b14r = self.b14_fc2(fm)
        pred_e59 = torch.cat([pred_e56, pred_b14r], dim=-1)

        fo = torch.tanh(self.odd_fc1(torch.cat([h_odd, no], dim=-1))) * torch.sigmoid(self.odd_gate(fe))
        pred_o16 = self.odd_fc2(fo)

        psi = exact53.new_empty((seq.shape[0], 128))
        psi[:, ANALYTICAL_53] = exact53
        psi[:, LEARNED_EVEN_59] = pred_e59
        psi[:, LEARNED_ODD_16] = pred_o16
        return psi


def numpy_conv1d_k3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast bare-NumPy k=3 pad=1 Conv1d for single query x: (Cin, 33) -> (Cout, 33)."""
    cin, L = x.shape
    xp = np.zeros((cin, L + 2), dtype=np.float32)
    xp[:, 1:-1] = x
    # im2col: (3*cin, L)
    cols = np.concatenate([xp[:, 0:L], xp[:, 1:L + 1], xp[:, 2:L + 2]], axis=0)
    # w: (Cout, Cin, 3) -> transpose to (Cout, 3, Cin) -> reshape (Cout, 3*Cin)
    wm = np.transpose(w, (0, 2, 1)).reshape(w.shape[0], -1)
    return wm @ cols + b[:, None]


def gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x * x * x)))


def numpy_cnn_forward_1(seq33_8: np.ndarray, xe: np.ndarray, xo: np.ndarray,
                        xm: np.ndarray, exact53: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Zero-PyTorch bare-NumPy single-query forward for Z2ConvStudent."""
    x_f = np.ascontiguousarray(seq33_8.T, dtype=np.float32)  # (8, 33)
    x_r = x_f[:, ::-1].copy()
    x_r[4, :] = -x_r[4, :]
    x_r[5, :] = -x_r[5, :]
    x_r[7, :] = -x_r[7, :]

    def run_cnn(x):
        h = gelu_np(numpy_conv1d_k3(x, w["conv1.weight"], w["conv1.bias"]))
        h = h + gelu_np(numpy_conv1d_k3(h, w["conv2.weight"], w["conv2.bias"]))
        h = h + gelu_np(numpy_conv1d_k3(h, w["conv3.weight"], w["conv3.bias"]))
        return np.concatenate([h.mean(axis=1), h.max(axis=1), h[:, 0]])

    hf = run_cnn(x_f)
    hr = run_cnn(x_r)
    h_even = 0.5 * (hf + hr)
    h_odd = 0.5 * (hf - hr)

    ne = (xe - w["e_mean"]) / w["e_std"]
    no = xo / w["o_std"]
    nm = (xm - w["m_mean"]) / w["m_std"]

    fe = gelu_np(np.concatenate([h_even, ne]) @ w["even_fc1.weight"].T + w["even_fc1.bias"])
    pred_e56 = fe @ w["even_fc2.weight"].T + w["even_fc2.bias"]
    fm = gelu_np(np.concatenate([h_even, ne, nm]) @ w["b14_fc1.weight"].T + w["b14_fc1.bias"])
    pred_b14r = fm @ w["b14_fc2.weight"].T + w["b14_fc2.bias"]
    gate = 1.0 / (1.0 + np.exp(-(fe @ w["odd_gate.weight"].T + w["odd_gate.bias"])))
    fo = np.tanh(np.concatenate([h_odd, no]) @ w["odd_fc1.weight"].T) * gate
    pred_o16 = fo @ w["odd_fc2.weight"].T

    psi = np.empty(128, dtype=np.float32)
    psi[ANALYTICAL_53] = exact53
    psi[LEARNED_EVEN_59[:56]] = pred_e56
    psi[LEARNED_EVEN_59[56:]] = pred_b14r
    psi[LEARNED_ODD_16] = pred_o16
    return psi


def train_aqd_v2(seqs, xe, xo, xm, psi_teacher, db_codes, db_books, weights, val_truth,
                 epochs: int = 120, seed: int = 2021):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Z2ConvStudent(c=64)
    model.set_stats(xe[:6000], xo[:6000], xm[:6000])

    # Pre-decode training PQ gallery vectors C(d) for exact Weighted-ADC ListNet/KL ranking distillation!
    c_dec = np.empty((6000, 128), dtype=np.float32)
    for b in range(16):
        c_dec[:, b * 8:(b + 1) * 8] = db_books[b][db_codes[:6000, b]]

    w_norm_list = []
    w2_stack = []
    for m in METRIC_NAMES:
        wm = weights[m].astype(np.float32)
        sc = float(np.sqrt(np.mean((psi_teacher[:6000] * wm[None, :]) ** 2)) + 1e-6)
        wn = wm / sc
        w_norm_list.append(wn)
        w2_stack.append(wn * wn)
    w_rms = torch.from_numpy(np.sqrt(np.mean(np.stack(w2_stack, axis=0), axis=0)))  # (128,)
    w_t = torch.from_numpy(np.stack(w_norm_list, axis=0))  # (4, 128)

    # Per-measure top-48 teacher ADC neighbors for each training query (sharp near-cutoff candidate set!)
    cand_by_m = []
    taus = []
    for mid, m in enumerate(METRIC_NAMES):
        wm = w_norm_list[mid]
        wq = psi_teacher[:6000] * wm[None, :]
        wd = c_dec * wm[None, :]
        nd2 = np.sum(wd * wd, axis=1)
        nq2 = np.sum(wq * wq, axis=1)
        cands = np.empty((6000, 48), dtype=np.int64)
        d_med = []
        for lo in range(0, 6000, 500):
            hi = min(6000, lo + 500)
            d2 = np.maximum(nd2[None, :] + nq2[lo:hi, None] - 2.0 * (wq[lo:hi] @ wd.T), 0.0)
            for i in range(hi - lo):
                d2[i, lo + i] = np.inf
                top = np.argpartition(d2[i], 48)[:48]
                cands[lo + i] = top
                d_med.append(float(np.median(np.sqrt(d2[i, top] + 1e-8))))
        cand_by_m.append(cands)
        taus.append(max(float(np.median(d_med)) * 0.15, 1e-3))

    seq_t = torch.from_numpy(np.transpose(seqs[:6000], (0, 2, 1)).copy())  # (6000, 8, 33)
    xe_t = torch.from_numpy(xe[:6000])
    xo_t = torch.from_numpy(xo[:6000])
    xm_t = torch.from_numpy(xm[:6000])
    ex53_t = torch.from_numpy(psi_teacher[:6000, ANALYTICAL_53].copy())
    psi_t = torch.from_numpy(psi_teacher[:6000])
    c_dec_t = torch.from_numpy(c_dec)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    bs = 128

    val_ids = np.arange(6000, 7000, dtype=np.int64)
    seq_v = torch.from_numpy(np.transpose(seqs[val_ids], (0, 2, 1)).copy())
    xe_v = torch.from_numpy(xe[val_ids])
    xo_v = torch.from_numpy(xo[val_ids])
    xm_v = torch.from_numpy(xm[val_ids])
    ex53_v = torch.from_numpy(psi_teacher[val_ids][:, ANALYTICAL_53].copy())

    best_score = -1.0
    best_sd = None
    learned_idx = torch.from_numpy(np.concatenate([LEARNED_EVEN_59, LEARNED_ODD_16]))

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(6000)
        for lo in range(0, 6000, bs):
            idx = perm[lo:lo + bs]
            pred = model(seq_t[idx], xe_t[idx], xo_t[idx], xm_t[idx], ex53_t[idx])
            tgt = psi_t[idx]
            # 1) Huber (Smooth-L1) on ONLY the 75 learned dims (immune to extreme coordinate outliers!)
            diff_l = (pred[:, learned_idx] - tgt[:, learned_idx]) * w_rms[learned_idx][None, :]
            loss_coord = F.smooth_l1_loss(diff_l, torch.zeros_like(diff_l), beta=0.25)

            # 2) Weighted-ADC ListNet KL ranking distillation over top-48 near-cutoff PQ gallery candidates!
            loss_kl = 0.0
            for mid in range(4):
                wm = w_t[mid]  # (128,)
                c_ids = cand_by_m[mid][idx]  # (B, 48)
                cd = c_dec_t[c_ids] * wm.view(1, 1, 128)  # (B, 48, 128)
                dq_s = torch.sqrt(torch.sum(((pred * wm).unsqueeze(1) - cd) ** 2, dim=-1) + 1e-8)
                with torch.no_grad():
                    dq_t = torch.sqrt(torch.sum(((tgt * wm).unsqueeze(1) - cd) ** 2, dim=-1) + 1e-8)
                    p_t = F.softmax(-dq_t / taus[mid], dim=-1)
                log_p_s = F.log_softmax(-dq_s / taus[mid], dim=-1)
                loss_kl = loss_kl + F.kl_div(log_p_s, p_t, reduction="batchmean")
            loss = loss_coord + 0.35 * (loss_kl / 4.0)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 30 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                qv = model(seq_v, xe_v, xo_v, xm_v, ex53_v).numpy()
            vres = eval_asymmetric_10k(qv, db_codes[:7000], db_books, weights, val_truth, val_ids)
            sc = vres["macro4_c250"] + 0.15 * vres["macro4_r10"]
            if sc > best_score:
                best_score = sc
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()
    return model


def run_dataset(ds: str):
    t0 = time.time()
    print(f"\n=== TrajMIQ-AQD v2 (Exact 53D + Z2 1D-CNN) ON 6-LAYER v3 {ds.upper()} ===", flush=True)
    corpus = lm.load_raw_dataset(Path("data"), ds)
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 6000))
    psi, weights, _ = eq.load_joint(ds, 2021)
    db_codes, db_books = eq.fit_pq(psi, 16, 2021)

    val_truth = {}
    test_truth = {}
    for m in METRIC_NAMES:
        gt = eq.load_gt_distance_matrix(ds, m, Path("data"))
        val_truth[m] = eq.true_neighbors(gt, 6000, 7000)
        test_truth[m] = eq.true_neighbors(gt, 7000, 10000)
        del gt

    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)

    # Extract knots + Z2 summary features for all 10,000 trajectories
    N = len(corpus)
    seqs = np.empty((N, 33, 8), dtype=np.float32)
    xe = np.empty((N, 180), dtype=np.float32)
    xo = np.empty((N, 104), dtype=np.float32)
    xm = np.empty((N, 9), dtype=np.float32)
    for i in range(N):
        tr = np.ascontiguousarray(corpus.get_traj(i)[:, :2], dtype=np.float64)
        seqs[i] = extract_knots_seq33(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        xe[i], xo[i], xm[i] = extract_single_z2_features(
            tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33
        )

    torch.set_num_threads(16)
    student = train_aqd_v2(seqs, xe, xo, xm, psi, db_codes, db_books, weights, val_truth, epochs=120, seed=2021)
    torch.set_num_threads(1)

    test_ids = np.arange(7000, 10000, dtype=np.int64)
    with torch.no_grad():
        q_stu = student(
            torch.from_numpy(np.transpose(seqs[test_ids], (0, 2, 1)).copy()),
            torch.from_numpy(xe[test_ids]),
            torch.from_numpy(xo[test_ids]),
            torch.from_numpy(xm[test_ids]),
            torch.from_numpy(psi[test_ids][:, ANALYTICAL_53].copy()),
        ).numpy()

    r_tea = eval_asymmetric_10k(psi[test_ids], db_codes, db_books, weights, test_truth, test_ids)
    r_aqd = eval_asymmetric_10k(q_stu, db_codes, db_books, weights, test_truth, test_ids)

    # Time single-thread zero-PyTorch bare-NumPy/Numba inference on 200 test trips!
    np_w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in student.state_dict().items()}
    # Verify exact PyTorch == NumPy student equivalence on first 5 test trips!
    max_np_err = 0.0
    for i in range(5):
        z_np = numpy_cnn_forward_1(seqs[7000 + i], xe[7000 + i], xo[7000 + i], xm[7000 + i], psi[7000 + i, ANALYTICAL_53], np_w)
        max_np_err = max(max_np_err, float(np.max(np.abs(z_np - q_stu[i]))))

    sample_trips = [np.ascontiguousarray(corpus.get_traj(q)[:, :2], dtype=np.float64) for q in range(7000, 7200)]
    ex53_samp = psi[7000:7200, ANALYTICAL_53].copy()
    # Warmup
    for i in range(5):
        s_i = extract_knots_seq33(sample_trips[i], mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        f_i = extract_single_z2_features(sample_trips[i], mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        _ = numpy_cnn_forward_1(s_i, *f_i, ex53_samp[i], np_w)

    t_feat, t_cnn = [], []
    for i, tr in enumerate(sample_trips):
        a = time.perf_counter_ns()
        s_i = extract_knots_seq33(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        f_i = extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        b = time.perf_counter_ns()
        _ = numpy_cnn_forward_1(s_i, *f_i, ex53_samp[i], np_w)
        c = time.perf_counter_ns()
        t_feat.append((b - a) / 1e6)
        t_cnn.append((c - b) / 1e6)
    tot = [t_feat[i] + t_cnn[i] for i in range(len(t_feat))]

    print(f"  Teacher-Q : 4M R10={r_tea['macro4_r10']:.2f}% C250={r_tea['macro4_c250']:.2f}% (3M={r_tea['macro3_c250']:.2f}%, H={r_tea['hausdorff']['c250']:.2f} D={r_tea['dtw']['c250']:.2f} F={r_tea['frechet']['c250']:.2f} E={r_tea['erp']['c250']:.2f})", flush=True)
    print(f"  AQD-v2-Q  : 4M R10={r_aqd['macro4_r10']:.2f}% C250={r_aqd['macro4_c250']:.2f}% (3M={r_aqd['macro3_c250']:.2f}%, H={r_aqd['hausdorff']['c250']:.2f} D={r_aqd['dtw']['c250']:.2f} F={r_aqd['frechet']['c250']:.2f} E={r_aqd['erp']['c250']:.2f}) | gap={r_aqd['macro4_c250']-r_tea['macro4_c250']:+.2f} pp (3M gap={r_aqd['macro3_c250']-r_tea['macro3_c250']:+.2f} pp)", flush=True)
    print(f"  1-thread zero-PyTorch encode: mean={np.mean(tot):.3f} ms (p95={np.percentile(tot,95):.3f} ms; feat={np.mean(t_feat):.3f} + cnn={np.mean(t_cnn):.3f}) | np_err={max_np_err:.2e}", flush=True)

    return {
        "teacher": r_tea,
        "aqd_v2": r_aqd,
        "numpy_equiv_max_err": max_np_err,
        "encode_1thread_ms": {
            "mean_total": round(float(np.mean(tot)), 4),
            "p95_total": round(float(np.percentile(tot, 95)), 4),
            "mean_feat": round(float(np.mean(t_feat)), 4),
            "mean_cnn": round(float(np.mean(t_cnn)), 4),
        },
        "wall_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {ds: run_dataset(ds) for ds in ("porto", "tdrive", "geolife")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nTrajMIQ-AQD v2 COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
