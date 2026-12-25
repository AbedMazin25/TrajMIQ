#!/usr/bin/env python3
"""TrajMIQ-AQD v3: Exact 53-D Analytical Pass-Through + Z2-Equivariant 1D-CNN with
Per-Bin Observation-Density Channels (in_ch=11, C=96, k=3) over 33 arc-length knots.

Adds 3 exact Z2-even per-bin raw-vertex channels [log1p(bin_count), bin_rad_mean,
bin_arc_frac] so DTW & ERP see exact discrete observation density along the curve.
Runs on all three 6-layer v3_mode=True 10K datasets AND Porto-1M (50K train, 1M gallery,
reporting single-thread zero-PyTorch CPU encode latency + end-to-end recall!).

From the repository root: python3 -m trajmiq.experiments.student_v3 --out results/trajmiq_r7/aqd_v3.json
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
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.student_features import (
    COS_8, KNOTS_33, QLEV_8, QSCALE_8, SIN_8,
    eval_asymmetric_10k, extract_single_z2_features,
)
from trajmiq.experiments.student_v2 import (
    ANALYTICAL_53, LEARNED_EVEN_59, LEARNED_ODD_16,
    gelu_np, numpy_conv1d_k3,
)
from trajmiq.experiments.refine_1m import SharedScan, load_gt
from trajmiq.core.constants import METRIC_NAMES


@nb.njit(fastmath=False)
def extract_knots_seq33_density(xy: np.ndarray, mu_x: float, mu_y: float, inv_sigma: float,
                                r_clip: float, knots33: np.ndarray) -> np.ndarray:
    """Extract (33, 11) sequence tensor along 33 constant-speed arc-length knots:
      [0..7]: asinh(x/R), asinh(y/R), asinh((x-mx)/R), asinh((y-my)/R),
              dx/spd, dy/spd, log1p(spd), turning_sin
      [8..10] (EXACT Z2-EVEN per-bin raw-vertex density/mass channels!):
              log1p(bin_point_count), log1p(bin_radial_sum), bin_point_frac
    """
    L = xy.shape[0]
    px = np.empty(L, dtype=np.float64)
    py = np.empty(L, dtype=np.float64)
    prad = np.empty(L, dtype=np.float64)
    for i in range(L):
        x = (float(xy[i, 0]) - mu_x) * inv_sigma
        y = (float(xy[i, 1]) - mu_y) * inv_sigma
        px[i] = x
        py[i] = y
        prad[i] = math.sqrt(x * x + y * y)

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

    # Symmetric soft-binned raw vertex count & radial mass onto 33 knots (exact Z2-even!)
    bin_cnt = np.zeros(33, dtype=np.float64)
    bin_rad = np.zeros(33, dtype=np.float64)
    for i in range(L):
        pos = s_bar[i] * 32.0
        lo = int(math.floor(pos))
        if lo < 0:
            lo = 0
        elif lo >= 32:
            lo = 31
        frac = pos - lo
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        w0 = 1.0 - frac
        w1 = frac
        bin_cnt[lo] += w0
        bin_cnt[lo + 1] += w1
        bin_rad[lo] += w0 * prad[i]
        bin_rad[lo + 1] += w1 * prad[i]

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

    seq = np.empty((33, 11), dtype=np.float32)
    inv_r = 1.0 / r_clip
    inv_l = 1.0 / float(L)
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
        if k > 0 and k < 32:
            d1x = gx[k] - gx[k - 1]; d1y = gy[k] - gy[k - 1]
            d2x = gx[k + 1] - gx[k]; d2y = gy[k + 1] - gy[k]
            n12 = math.sqrt((d1x * d1x + d1y * d1y) * (d2x * d2x + d2y * d2y)) + 1e-8
            seq[k, 7] = np.float32((d1x * d2y - d1y * d2x) / n12)
        else:
            seq[k, 7] = np.float32(0.0)
        # Exact Z2-even local density/mass channels
        seq[k, 8] = np.float32(math.log1p(bin_cnt[k]))
        seq[k, 9] = np.float32(math.log1p(bin_rad[k]))
        seq[k, 10] = np.float32(bin_cnt[k] * inv_l)
    return seq


def reverse_seq33_11_torch(seq: torch.Tensor) -> torch.Tensor:
    rev = torch.flip(seq, dims=[2]).clone()
    rev[:, 4, :] = -rev[:, 4, :]
    rev[:, 5, :] = -rev[:, 5, :]
    rev[:, 7, :] = -rev[:, 7, :]
    return rev


class Z2ConvStudentV3(nn.Module):
    """Z2-equivariant 3-layer 1D-CNN (C=96, in=11, k=3) + Exact 53D Analytical Pass-Through.
    For legacy v3_mode=False (Porto-1M), allows unrestricted prediction of ungraded blocks
    B6, B7, B15, B14[5:8] while keeping exact Z2 parity on v3_mode=True checkpoints!
    """
    def __init__(self, c: int = 96, d_even: int = 180, d_odd: int = 104, d_mass: int = 9,
                 legacy_ungraded: bool = False):
        super().__init__()
        self.c = c
        self.legacy_ungraded = legacy_ungraded
        self.conv1 = nn.Conv1d(11, c, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.register_buffer("e_mean", torch.zeros(d_even))
        self.register_buffer("e_std", torch.ones(d_even))
        self.register_buffer("o_std", torch.ones(d_odd))
        self.register_buffer("m_mean", torch.zeros(d_mass))
        self.register_buffer("m_std", torch.ones(d_mass))

        # Pool mean + max + start + mid -> 4*c
        if not legacy_ungraded:
            self.even_fc1 = nn.Linear(4 * c + d_even, 320)
            self.even_fc2 = nn.Linear(320, 56)
            self.b14_fc1 = nn.Linear(4 * c + d_even + d_mass, 128)
            self.b14_fc2 = nn.Linear(128, 3)
            self.odd_fc1 = nn.Linear(4 * c + d_odd, 192, bias=False)
            self.odd_gate = nn.Linear(320, 192)
            self.odd_fc2 = nn.Linear(192, 16, bias=False)
        else:
            # Legacy v3_mode=False: even blocks B2..B5,B8 (40D) stay strictly even;
            # B9 (8D) stays strictly odd; ungraded B6,B7,B15,B14[5:8] (27D) take [hf, ne, no, nm]
            self.even_fc1 = nn.Linear(4 * c + d_even, 256)
            self.even_fc2 = nn.Linear(256, 40)  # B2..B5 (16..47), B8 (64..71)
            self.odd_fc1 = nn.Linear(4 * c + d_odd, 128, bias=False)
            self.odd_gate = nn.Linear(256, 128)
            self.odd_fc2 = nn.Linear(128, 8, bias=False)  # B9 (72..79)
            self.seq_fc1 = nn.Linear(4 * c + d_even + d_odd + d_mass, 256)
            self.seq_fc2 = nn.Linear(256, 27)  # B6,B7 (48..63), B14[5:8] (117..119), B15 (120..127)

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
        return torch.cat([h.mean(dim=2), h.amax(dim=2), h[:, :, 0], h[:, :, 16]], dim=1)

    def forward(self, seq: torch.Tensor, xe: torch.Tensor, xo: torch.Tensor,
                xm: torch.Tensor, exact53: torch.Tensor) -> torch.Tensor:
        hf = self._cnn(seq)
        hr = self._cnn(reverse_seq33_11_torch(seq))
        h_even = 0.5 * (hf + hr)
        h_odd = 0.5 * (hf - hr)

        ne = (xe - self.e_mean) / self.e_std
        no = xo / self.o_std
        nm = (xm - self.m_mean) / self.m_std

        psi = exact53.new_empty((seq.shape[0], 128))
        psi[:, ANALYTICAL_53] = exact53
        if not self.legacy_ungraded:
            fe = F.gelu(self.even_fc1(torch.cat([h_even, ne], dim=-1)))
            psi[:, 16:72] = self.even_fc2(fe)
            fm = F.gelu(self.b14_fc1(torch.cat([h_even, ne, nm], dim=-1)))
            psi[:, 117:120] = self.b14_fc2(fm)
            fo = torch.tanh(self.odd_fc1(torch.cat([h_odd, no], dim=-1))) * torch.sigmoid(self.odd_gate(fe))
            psi[:, LEARNED_ODD_16] = self.odd_fc2(fo)
        else:
            fe = F.gelu(self.even_fc1(torch.cat([h_even, ne], dim=-1)))
            ev40 = self.even_fc2(fe)
            psi[:, 16:48] = ev40[:, :32]
            psi[:, 64:72] = ev40[:, 32:]
            fo = torch.tanh(self.odd_fc1(torch.cat([h_odd, no], dim=-1))) * torch.sigmoid(self.odd_gate(fe))
            psi[:, 72:80] = self.odd_fc2(fo)
            fs = F.gelu(self.seq_fc1(torch.cat([hf, ne, no, nm], dim=-1)))
            sq27 = self.seq_fc2(fs)
            psi[:, 48:64] = sq27[:, :16]
            psi[:, 117:120] = sq27[:, 16:19]
            psi[:, 120:128] = sq27[:, 19:27]
        return psi


def numpy_v3_forward_1(seq33_11: np.ndarray, xe: np.ndarray, xo: np.ndarray,
                       xm: np.ndarray, exact53: np.ndarray, w: dict[str, np.ndarray],
                       legacy_ungraded: bool = False) -> np.ndarray:
    x_f = np.ascontiguousarray(seq33_11.T, dtype=np.float32)  # (11, 33)
    x_r = x_f[:, ::-1].copy()
    x_r[4, :] = -x_r[4, :]; x_r[5, :] = -x_r[5, :]; x_r[7, :] = -x_r[7, :]

    def run_cnn(x):
        h = gelu_np(numpy_conv1d_k3(x, w["conv1.weight"], w["conv1.bias"]))
        h = h + gelu_np(numpy_conv1d_k3(h, w["conv2.weight"], w["conv2.bias"]))
        h = h + gelu_np(numpy_conv1d_k3(h, w["conv3.weight"], w["conv3.bias"]))
        return np.concatenate([h.mean(axis=1), h.max(axis=1), h[:, 0], h[:, 16]])

    hf = run_cnn(x_f)
    hr = run_cnn(x_r)
    h_even = 0.5 * (hf + hr)
    h_odd = 0.5 * (hf - hr)
    ne = (xe - w["e_mean"]) / w["e_std"]
    no = xo / w["o_std"]
    nm = (xm - w["m_mean"]) / w["m_std"]

    psi = np.empty(128, dtype=np.float32)
    psi[ANALYTICAL_53] = exact53
    if not legacy_ungraded:
        fe = gelu_np(np.concatenate([h_even, ne]) @ w["even_fc1.weight"].T + w["even_fc1.bias"])
        psi[16:72] = fe @ w["even_fc2.weight"].T + w["even_fc2.bias"]
        fm = gelu_np(np.concatenate([h_even, ne, nm]) @ w["b14_fc1.weight"].T + w["b14_fc1.bias"])
        psi[117:120] = fm @ w["b14_fc2.weight"].T + w["b14_fc2.bias"]
        g = 1.0 / (1.0 + np.exp(-(fe @ w["odd_gate.weight"].T + w["odd_gate.bias"])))
        fo = np.tanh(np.concatenate([h_odd, no]) @ w["odd_fc1.weight"].T) * g
        psi[LEARNED_ODD_16] = fo @ w["odd_fc2.weight"].T
    else:
        fe = gelu_np(np.concatenate([h_even, ne]) @ w["even_fc1.weight"].T + w["even_fc1.bias"])
        ev40 = fe @ w["even_fc2.weight"].T + w["even_fc2.bias"]
        psi[16:48] = ev40[:32]; psi[64:72] = ev40[32:]
        g = 1.0 / (1.0 + np.exp(-(fe @ w["odd_gate.weight"].T + w["odd_gate.bias"])))
        fo = np.tanh(np.concatenate([h_odd, no]) @ w["odd_fc1.weight"].T) * g
        psi[72:80] = fo @ w["odd_fc2.weight"].T
        fs = gelu_np(np.concatenate([hf, ne, no, nm]) @ w["seq_fc1.weight"].T + w["seq_fc1.bias"])
        sq27 = fs @ w["seq_fc2.weight"].T + w["seq_fc2.bias"]
        psi[48:64] = sq27[:16]; psi[117:120] = sq27[16:19]; psi[120:128] = sq27[19:27]
    return psi


def train_v3(seqs_tr, xe_tr, xo_tr, xm_tr, psi_tr, c_dec_tr, weights,
             legacy_ungraded: bool, epochs: int = 120, seed: int = 2021):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_tr = len(psi_tr)
    model = Z2ConvStudentV3(c=96, legacy_ungraded=legacy_ungraded)
    model.set_stats(xe_tr, xo_tr, xm_tr)

    w_norm_list, w2_stack = [], []
    for m in METRIC_NAMES:
        wm = weights[m].astype(np.float32)
        sc = float(np.sqrt(np.mean((psi_tr * wm[None, :]) ** 2)) + 1e-6)
        wn = wm / sc
        w_norm_list.append(wn)
        w2_stack.append(wn * wn)
    w_rms = torch.from_numpy(np.sqrt(np.mean(np.stack(w2_stack, axis=0), axis=0)))
    w_t = torch.from_numpy(np.stack(w_norm_list, axis=0))

    # Mine 48 sharp teacher ADC candidates on a 6,000-row sub-gallery for fast ListNet KL
    gal_n = min(n_tr, 6000)
    cand_by_m, taus = [], []
    for mid in range(4):
        wm = w_norm_list[mid]
        wq = psi_tr * wm[None, :]
        wd = c_dec_tr[:gal_n] * wm[None, :]
        nd2 = np.sum(wd * wd, axis=1)
        nq2 = np.sum(wq * wq, axis=1)
        cands = np.empty((n_tr, 48), dtype=np.int64)
        d_med = []
        for lo in range(0, n_tr, 1000):
            hi = min(n_tr, lo + 1000)
            d2 = np.maximum(nd2[None, :] + nq2[lo:hi, None] - 2.0 * (wq[lo:hi] @ wd.T), 0.0)
            for i in range(hi - lo):
                if lo + i < gal_n:
                    d2[i, lo + i] = np.inf
                top = np.argpartition(d2[i], 48)[:48]
                cands[lo + i] = top
                if (lo + i) % 10 == 0:
                    d_med.append(float(np.median(np.sqrt(d2[i, top] + 1e-8))))
        cand_by_m.append(cands)
        taus.append(max(float(np.median(d_med)) * 0.15, 1e-3))

    seq_t = torch.from_numpy(np.transpose(seqs_tr, (0, 2, 1)).copy())
    xe_t = torch.from_numpy(xe_tr)
    xo_t = torch.from_numpy(xo_tr)
    xm_t = torch.from_numpy(xm_tr)
    ex53_t = torch.from_numpy(psi_tr[:, ANALYTICAL_53].copy())
    psi_t = torch.from_numpy(psi_tr)
    c_dec_t = torch.from_numpy(c_dec_tr[:gal_n])

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    bs = 128 if n_tr <= 10000 else 256
    learned_idx = torch.from_numpy(np.concatenate([LEARNED_EVEN_59, LEARNED_ODD_16]))

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for lo in range(0, n_tr, bs):
            idx = perm[lo:lo + bs]
            pred = model(seq_t[idx], xe_t[idx], xo_t[idx], xm_t[idx], ex53_t[idx])
            tgt = psi_t[idx]
            diff_l = (pred[:, learned_idx] - tgt[:, learned_idx]) * w_rms[learned_idx][None, :]
            loss_coord = F.smooth_l1_loss(diff_l, torch.zeros_like(diff_l), beta=0.20)
            loss_kl = 0.0
            for mid in range(4):
                wm = w_t[mid]
                cd = c_dec_t[cand_by_m[mid][idx]] * wm.view(1, 1, 128)
                dq_s = torch.sqrt(torch.sum(((pred * wm).unsqueeze(1) - cd) ** 2, dim=-1) + 1e-8)
                with torch.no_grad():
                    dq_t = torch.sqrt(torch.sum(((tgt * wm).unsqueeze(1) - cd) ** 2, dim=-1) + 1e-8)
                    p_t = F.softmax(-dq_t / taus[mid], dim=-1)
                loss_kl = loss_kl + F.kl_div(F.log_softmax(-dq_s / taus[mid], dim=-1), p_t, reduction="batchmean")
            loss = loss_coord + 0.40 * (loss_kl / 4.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def run_dataset(ds: str):
    t0 = time.time()
    big = ds == "porto_1m"
    print(f"\n=== TrajMIQ-AQD v3 (Exact 53D + Density-Aware Z2 1D-CNN C=96) ON {ds.upper()} ===", flush=True)
    if big:
        corpus = lm.load_raw_dataset(Path("data/porto_1m"))
        norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
        model_t, psi, _ = req.load_model("shared", norm)
        with torch.no_grad():
            weights = {m: model_t.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRIC_NAMES}
        shared = SharedScan(weights["dtw"], psi, np.ones(128, dtype=np.float32))
        db_codes, db_books = shared.codes, shared.centers
        train_ids = np.arange(0, 50000, dtype=np.int64)
        test_ids = np.arange(999800, 1000000, dtype=np.int64)
        test_truth = {m: load_gt(Path(f"data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy")) for m in METRIC_NAMES}
        epochs = 50
    else:
        corpus = lm.load_raw_dataset(Path("data"), ds)
        norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 6000))
        psi, weights, _ = eq.load_joint(ds, 2021)
        db_codes, db_books = eq.fit_pq(psi, 16, 2021)
        train_ids = np.arange(0, 6000, dtype=np.int64)
        test_ids = np.arange(7000, 10000, dtype=np.int64)
        test_truth = {}
        for m in METRIC_NAMES:
            gt = eq.load_gt_distance_matrix(ds, m, Path("data"))
            test_truth[m] = eq.true_neighbors(gt, 7000, 10000)
            del gt
        epochs = 120

    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)

    def extract_subset(id_list):
        n = len(id_list)
        s = np.empty((n, 33, 11), dtype=np.float32)
        e = np.empty((n, 180), dtype=np.float32)
        o = np.empty((n, 104), dtype=np.float32)
        m_a = np.empty((n, 9), dtype=np.float32)
        for k, tid in enumerate(id_list):
            tr = np.ascontiguousarray(corpus.get_traj(int(tid))[:, :2], dtype=np.float64)
            s[k] = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
            e[k], o[k], m_a[k] = extract_single_z2_features(
                tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33
            )
        return s, e, o, m_a

    s_tr, e_tr, o_tr, m_tr = extract_subset(train_ids)
    s_te, e_te, o_te, m_te = extract_subset(test_ids)
    c_dec_tr = np.empty((len(train_ids), 128), dtype=np.float32)
    for b in range(16):
        c_dec_tr[:, b * 8:(b + 1) * 8] = db_books[b][db_codes[train_ids, b]]

    torch.set_num_threads(16)
    student = train_v3(s_tr, e_tr, o_tr, m_tr, psi[train_ids], c_dec_tr, weights,
                       legacy_ungraded=big, epochs=epochs, seed=2021)
    torch.set_num_threads(1)

    with torch.no_grad():
        q_stu = student(
            torch.from_numpy(np.transpose(s_te, (0, 2, 1)).copy()),
            torch.from_numpy(e_te), torch.from_numpy(o_te), torch.from_numpy(m_te),
            torch.from_numpy(psi[test_ids][:, ANALYTICAL_53].copy()),
        ).numpy()

    r_tea = eval_asymmetric_10k(psi[test_ids], db_codes, db_books, weights, test_truth, test_ids)
    r_aqd = eval_asymmetric_10k(q_stu, db_codes, db_books, weights, test_truth, test_ids)

    # Time single-thread zero-PyTorch bare-NumPy inference on 200 real test trajectories!
    np_w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in student.state_dict().items()}
    sample_ids = test_ids[:200]
    sample_trips = [np.ascontiguousarray(corpus.get_traj(int(q))[:, :2], dtype=np.float64) for q in sample_ids]
    ex53_samp = psi[sample_ids][:, ANALYTICAL_53].copy()
    for i in range(5):
        si = extract_knots_seq33_density(sample_trips[i], mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        fi = extract_single_z2_features(sample_trips[i], mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        _ = numpy_v3_forward_1(si, *fi, ex53_samp[i], np_w, legacy_ungraded=big)

    t_feat, t_cnn = [], []
    for i, tr in enumerate(sample_trips):
        a = time.perf_counter_ns()
        si = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        fi = extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        b = time.perf_counter_ns()
        _ = numpy_v3_forward_1(si, *fi, ex53_samp[i], np_w, legacy_ungraded=big)
        c = time.perf_counter_ns()
        t_feat.append((b - a) / 1e6)
        t_cnn.append((c - b) / 1e6)
    tot = [t_feat[i] + t_cnn[i] for i in range(len(t_feat))]

    print(f"  Teacher-Q : 4M R10={r_tea['macro4_r10']:.2f}% C250={r_tea['macro4_c250']:.2f}% (3M={r_tea['macro3_c250']:.2f}%, H={r_tea['hausdorff']['c250']:.2f} D={r_tea['dtw']['c250']:.2f} F={r_tea['frechet']['c250']:.2f} E={r_tea['erp']['c250']:.2f})", flush=True)
    print(f"  AQD-v3-Q  : 4M R10={r_aqd['macro4_r10']:.2f}% C250={r_aqd['macro4_c250']:.2f}% (3M={r_aqd['macro3_c250']:.2f}%, H={r_aqd['hausdorff']['c250']:.2f} D={r_aqd['dtw']['c250']:.2f} F={r_aqd['frechet']['c250']:.2f} E={r_aqd['erp']['c250']:.2f}) | gap={r_aqd['macro4_c250']-r_tea['macro4_c250']:+.2f} pp (3M gap={r_aqd['macro3_c250']-r_tea['macro3_c250']:+.2f} pp)", flush=True)
    print(f"  1-thread zero-PyTorch encode: mean={np.mean(tot):.3f} ms (p95={np.percentile(tot,95):.3f} ms; feat={np.mean(t_feat):.3f} + cnn={np.mean(t_cnn):.3f})", flush=True)

    return {
        "teacher": r_tea,
        "aqd_v3": r_aqd,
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
    ap.add_argument("--datasets", nargs="+", default=["porto", "tdrive", "geolife", "porto_1m"])
    args = ap.parse_args()
    out = {ds: run_dataset(ds) for ds in args.datasets}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nTrajMIQ-AQD v3 COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
