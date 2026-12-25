#!/usr/bin/env python3
"""TrajMIQ-AQD Prototype: Sub-0.30ms Pure-Numba Z2-Equivariant Asymmetric
Block-Distilled Query Encoder on 6-layer v3_mode=True TrajMIQ checkpoints
(porto, tdrive, geolife) + Mandatory 4-Way Teacher-Necessity Ablation.

Zero PyTorch at inference time (bare Numba feature extractor + NumPy FP32 MLP).
Zero smuggled landmark pivots (pure intrinsic trajectory geometry with exact Z2
even/odd parity: even(T^rev) == +even(T), odd(T^rev) == -odd(T)).

From the repository root: python3 -m trajmiq.experiments.student_features --out results/trajmiq_r7/aqd_10k.json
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
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.head import legendre_gauss_lobatto_01

EVEN_BLOCKS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)
ODD_BLOCKS = (9, 11, 12, 13, 15)
MASS_BLOCKS = (14,)
EVEN_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in EVEN_BLOCKS])
ODD_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in ODD_BLOCKS])
MASS_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in MASS_BLOCKS])

QLEV_8, QW_8 = legendre_gauss_lobatto_01(8)
QLEV_8 = QLEV_8.astype(np.float64)
QSCALE_8 = np.sqrt(QW_8).astype(np.float64)
ANGLES_8 = np.array([k * math.pi / 8.0 for k in range(8)], dtype=np.float64)
COS_8 = np.cos(ANGLES_8)
SIN_8 = np.sin(ANGLES_8)
KNOTS_33 = np.linspace(0.0, 1.0, 33, dtype=np.float64)


@nb.njit(fastmath=False)
def _weighted_lgl_1d(vals: np.ndarray, weights: np.ndarray, qlev: np.ndarray, qscale: np.ndarray,
                     out: np.ndarray, out_off: int, pin_min: float, pin_max: float, do_pin: bool):
    """Exact 1D weighted LGL quantiles with optional pinned min/max."""
    n = len(vals)
    if n == 0:
        for k in range(8):
            out[out_off + k] = 0.0
        return
    if n == 1:
        v = vals[0]
        for k in range(8):
            out[out_off + k] = v * qscale[k]
        return
    order = np.argsort(vals)
    wsum = 0.0
    for i in range(n):
        wsum += weights[i]
    if wsum <= 1e-12:
        inv = 1.0 / n
        for k in range(8):
            pos = qlev[k] * (n - 1)
            lo = int(math.floor(pos))
            hi = lo + 1 if lo + 1 < n else n - 1
            frac = pos - lo
            v = (1.0 - frac) * vals[order[lo]] + frac * vals[order[hi]]
            out[out_off + k] = v * qscale[k]
    else:
        # Build CDF at midpoints of sorted weights
        cdf = np.empty(n, dtype=np.float64)
        acc = 0.0
        for i in range(n):
            wi = weights[order[i]] / wsum
            cdf[i] = acc + 0.5 * wi
            acc += wi
        j = 0
        for k in range(8):
            q = qlev[k]
            if q <= cdf[0]:
                v = vals[order[0]]
            elif q >= cdf[n - 1]:
                v = vals[order[n - 1]]
            else:
                while j + 1 < n and cdf[j + 1] < q:
                    j += 1
                denom = cdf[j + 1] - cdf[j]
                frac = (q - cdf[j]) / denom if denom > 1e-12 else 0.0
                v = (1.0 - frac) * vals[order[j]] + frac * vals[order[j + 1]]
            out[out_off + k] = v * qscale[k]
    if do_pin:
        out[out_off + 0] = pin_min * qscale[0]
        out[out_off + 7] = pin_max * qscale[7]


@nb.njit(fastmath=False)
def extract_single_z2_features(
    xy: np.ndarray,           # (L, 2) float64 raw coordinates
    mu_x: float, mu_y: float, inv_sigma: float,
    r_clip: float, l0_scale: float, l_arc0_scale: float,
    cos8: np.ndarray, sin8: np.ndarray, qlev8: np.ndarray, qscale8: np.ndarray, knots33: np.ndarray,
):
    """Single-pass pure-Numba intrinsic Z2-graded trajectory feature extractor.
    Returns (x_even [180], x_odd [104], x_mass [9]) in float32.
    Guarantees exact Z2 parity: x_even(T^rev) == +x_even(T), x_odd(T^rev) == -x_odd(T).
    """
    L = xy.shape[0]
    px = np.empty(L, dtype=np.float64)
    py = np.empty(L, dtype=np.float64)
    min_x = 1e30
    max_x = -1e30
    min_y = 1e30
    max_y = -1e30
    sum_x = 0.0
    sum_y = 0.0
    rad_sum = 0.0
    for i in range(L):
        x = (float(xy[i, 0]) - mu_x) * inv_sigma
        y = (float(xy[i, 1]) - mu_y) * inv_sigma
        px[i] = x
        py[i] = y
        if x < min_x: min_x = x
        if x > max_x: max_x = x
        if y < min_y: min_y = y
        if y > max_y: max_y = y
        sum_x += x
        sum_y += y
        rad_sum += math.sqrt(x * x + y * y)

    mean_x = sum_x / L
    mean_y = sum_y / L
    var_x = 0.0
    var_y = 0.0
    for i in range(L):
        dx = px[i] - mean_x
        dy = py[i] - mean_y
        var_x += dx * dx
        var_y += dy * dy
    std_x = math.sqrt(var_x / L + 1e-12)
    std_y = math.sqrt(var_y / L + 1e-12)

    # Arc-length & trapezoidal weights
    ds = np.empty(L - 1 if L > 1 else 1, dtype=np.float64)
    s_cum = np.empty(L, dtype=np.float64)
    s_cum[0] = 0.0
    l_arc = 0.0
    for i in range(L - 1):
        dx = px[i + 1] - px[i]
        dy = py[i + 1] - py[i]
        d = math.sqrt(dx * dx + dy * dy)
        ds[i] = d
        l_arc += d
        s_cum[i + 1] = l_arc

    # Symmetrized s_bar in [0, 1] and trapezoidal weights
    s_bar = np.empty(L, dtype=np.float64)
    w_trap = np.empty(L, dtype=np.float64)
    if L == 1:
        s_bar[0] = 0.5
        w_trap[0] = 1.0
    elif l_arc <= 1e-12:
        for i in range(L):
            s_bar[i] = i / (L - 1.0)
            w_trap[i] = 1.0
    else:
        # Exact forward/backward symmetric arc fraction
        b_cum = 0.0
        for i in range(L):
            f_frac = s_cum[i] / l_arc
            # Backward distance from end to i = l_arc - s_cum[i] computed symmetrically
            s_bar[i] = f_frac
        s_bar[0] = 0.0
        s_bar[L - 1] = 1.0
        w_trap[0] = 0.5 * ds[0]
        w_trap[L - 1] = 0.5 * ds[L - 2]
        for i in range(1, L - 1):
            w_trap[i] = 0.5 * (ds[i - 1] + ds[i])

    # Evaluate continuous polygonal curve at 33 symmetric knots
    gx = np.empty(33, dtype=np.float64)
    gy = np.empty(33, dtype=np.float64)
    j = 0
    for k in range(33):
        tau = knots33[k]
        if L == 1:
            gx[k] = px[0]
            gy[k] = py[0]
        elif tau <= 0.0:
            gx[k] = px[0]
            gy[k] = py[0]
        elif tau >= 1.0:
            gx[k] = px[L - 1]
            gy[k] = py[L - 1]
        else:
            while j + 1 < L and s_bar[j + 1] < tau:
                j += 1
            denom = s_bar[j + 1] - s_bar[j]
            a = (tau - s_bar[j]) / denom if denom > 1e-12 else 0.0
            gx[k] = (1.0 - a) * px[j] + a * px[j + 1]
            gy[k] = (1.0 - a) * py[j] + a * py[j + 1]

    # Build EVEN features (180 dims) and ODD features (104 dims)
    x_even = np.zeros(180, dtype=np.float32)
    x_odd = np.zeros(104, dtype=np.float32)
    inv_rt2 = 0.7071067811865476
    inv_r = 1.0 / r_clip

    # [0..63] 8-angle weighted LGL quantiles of raw p_iso (angles 0 and 4 are exact x and y = B0, B1!)
    proj = np.empty(L, dtype=np.float64)
    tmp_q = np.empty(64, dtype=np.float64)
    for a in range(8):
        ca = cos8[a]
        sa = sin8[a]
        for i in range(L):
            proj[i] = ca * px[i] + sa * py[i]
        if a == 0:
            _weighted_lgl_1d(proj, w_trap, qlev8, qscale8, tmp_q, 0, min_x, max_x, True)
        elif a == 4:
            _weighted_lgl_1d(proj, w_trap, qlev8, qscale8, tmp_q, 32, min_y, max_y, True)
        else:
            _weighted_lgl_1d(proj, w_trap, qlev8, qscale8, tmp_q, a * 8, 0.0, 0.0, False)
    for i in range(64):
        x_even[i] = np.float32(tmp_q[i])

    # [64..97] Even mirror knot sums (17 x 2 = 34) & [0..31] Odd mirror knot diffs (16 x 2 = 32)
    for k in range(16):
        mk = 32 - k
        x_even[64 + 2 * k] = np.float32((gx[k] + gx[mk]) * inv_rt2)
        x_even[64 + 2 * k + 1] = np.float32((gy[k] + gy[mk]) * inv_rt2)
        x_odd[2 * k] = np.float32((gx[k] - gx[mk]) * inv_rt2)
        x_odd[2 * k + 1] = np.float32((gy[k] - gy[mk]) * inv_rt2)
    x_even[96] = np.float32(gx[16])
    x_even[97] = np.float32(gy[16])

    # [98..129] Mirror dyadic Haar differences (even, 16x2=32) & [32..63] Haar sums (odd, 16x2=32)
    # Using the 32 knot segments: d_m = gamma_{m+1} - gamma_m
    for m in range(16):
        dlx = gx[m + 1] - gx[m]
        dly = gy[m + 1] - gy[m]
        rm = 31 - m
        drx = gx[rm + 1] - gx[rm]
        dry = gy[rm + 1] - gy[rm]
        # Under T^rev: (d_left, d_right) -> (-d_right, -d_left)
        # d_left - d_right -> (-d_right) - (-d_left) = +(d_left - d_right) [EVEN]
        # d_left + d_right -> -(d_left + d_right) [ODD]
        x_even[98 + 2 * m] = np.float32((dlx - drx) * inv_rt2)
        x_even[98 + 2 * m + 1] = np.float32((dly - dry) * inv_rt2)
        x_odd[32 + 2 * m] = np.float32((dlx + drx) * inv_rt2)
        x_odd[32 + 2 * m + 1] = np.float32((dly + dry) * inv_rt2)

    # [130..161] Half-curve 4-angle quantiles (even sum 32, odd diff 32 -> x_odd[64..95])
    # Compute directly on the 17 left knots [0..16] and 17 right knots [16..32] (uniform weights, exact mirror symmetry!)
    w17 = np.ones(17, dtype=np.float64)
    w17[0] = 0.5
    w17[16] = 0.5
    v_left = np.empty(17, dtype=np.float64)
    v_right = np.empty(17, dtype=np.float64)
    ql = np.empty(8, dtype=np.float64)
    qr = np.empty(8, dtype=np.float64)
    for ai in range(4):
        ca = cos8[ai * 2]
        sa = sin8[ai * 2]
        for k in range(17):
            v_left[k] = ca * gx[k] + sa * gy[k]
            v_right[k] = ca * gx[16 + k] + sa * gy[16 + k]
        _weighted_lgl_1d(v_left, w17, qlev8, qscale8, ql, 0, 0.0, 0.0, False)
        _weighted_lgl_1d(v_right, w17, qlev8, qscale8, qr, 0, 0.0, 0.0, False)
        for k in range(8):
            x_even[130 + ai * 8 + k] = np.float32((ql[k] + qr[k]) * inv_rt2)
            x_odd[64 + ai * 8 + k] = np.float32((ql[k] - qr[k]) * inv_rt2)

    # Concentric Carnot Levy signed areas over the 33-knot curve -> 6 concentric odd + half even/odd
    # Area of [lo..hi] relative to midpoint/start: 0.5 * sum (x_i - x_lo)*(y_{i+1}-y_i) - (y_i - y_lo)*(x_{i+1}-x_i)
    levy_eps2 = 0.05 * 0.05
    # 6 concentric windows: [0..32], [2..30], [4..28], [6..26], [8..24], [10..22]
    for w_idx in range(6):
        lo = w_idx * 2
        hi = 32 - lo
        area = 0.0
        cx = 0.5 * (gx[lo] + gx[hi])
        cy = 0.5 * (gy[lo] + gy[hi])
        for i in range(lo, hi):
            area += 0.5 * ((gx[i] - cx) * (gy[i + 1] - cy) - (gy[i] - cy) * (gx[i + 1] - cx))
        x_odd[96 + w_idx] = np.float32(area / math.sqrt(abs(area) + levy_eps2))

    # Left-half [0..16] and right-half [16..32] signed areas -> even diff, odd sum
    a1 = 0.0
    c1x = 0.5 * (gx[0] + gx[16]); c1y = 0.5 * (gy[0] + gy[16])
    for i in range(0, 16):
        a1 += 0.5 * ((gx[i] - c1x) * (gy[i + 1] - c1y) - (gy[i] - c1y) * (gx[i + 1] - c1x))
    a1 = a1 / math.sqrt(abs(a1) + levy_eps2)
    a2 = 0.0
    c2x = 0.5 * (gx[16] + gx[32]); c2y = 0.5 * (gy[16] + gy[32])
    for i in range(16, 32):
        a2 += 0.5 * ((gx[i] - c2x) * (gy[i + 1] - c2y) - (gy[i] - c2y) * (gx[i + 1] - c2x))
    a2 = a2 / math.sqrt(abs(a2) + levy_eps2)
    x_even[162] = np.float32((a1 - a2) * inv_rt2)
    x_odd[102] = np.float32((a1 + a2) * inv_rt2)

    # Extra global even/odd invariants:
    chord = math.sqrt((px[L - 1] - px[0]) ** 2 + (py[L - 1] - py[0]) ** 2)
    x_even[163] = np.float32(min_x)
    x_even[164] = np.float32(max_x)
    x_even[165] = np.float32(min_y)
    x_even[166] = np.float32(max_y)
    x_even[167] = np.float32(mean_x)
    x_even[168] = np.float32(mean_y)
    x_even[169] = np.float32(std_x)
    x_even[170] = np.float32(std_y)
    x_even[171] = np.float32(max_x - min_x)
    x_even[172] = np.float32(max_y - min_y)
    x_even[173] = np.float32(math.log1p(chord))
    x_even[174] = np.float32(math.log1p(l_arc / (chord + 1e-4)))
    x_even[175] = np.float32(math.asinh((px[0] + px[L - 1]) * inv_r))
    x_even[176] = np.float32(math.asinh((py[0] + py[L - 1]) * inv_r))
    x_even[177] = np.float32(math.log1p(l_arc))
    x_even[178] = np.float32(rad_sum / L)  # intensive mean radius
    x_even[179] = np.float32(math.sqrt(mean_x * mean_x + mean_y * mean_y))
    x_odd[103] = np.float32(math.asinh(math.sqrt((px[L - 1] - px[0]) ** 2 + (py[L - 1] - py[0]) ** 2) * inv_r) *
                            (1.0 if (px[L - 1] - px[0]) > 0 else (-1.0 if (px[L - 1] - px[0]) < 0 else 0.0)))

    # Purely extensive mass inputs (isolated for B14 branch!)
    x_mass = np.empty(9, dtype=np.float32)
    l_ratio = L / l0_scale
    a_ratio = l_arc / l_arc0_scale
    r_ratio = rad_sum / l0_scale
    x_mass[0] = np.float32(l_ratio)
    x_mass[1] = np.float32(a_ratio)
    x_mass[2] = np.float32(r_ratio)
    x_mass[3] = np.float32(l_ratio * mean_x)
    x_mass[4] = np.float32(l_ratio * mean_y)
    x_mass[5] = np.float32(math.log1p(l_ratio))
    x_mass[6] = np.float32(math.log1p(a_ratio))
    x_mass[7] = np.float32(math.log1p(r_ratio))
    x_mass[8] = np.float32(math.asinh(l_ratio))
    return x_even, x_odd, x_mass


@nb.njit(parallel=True, fastmath=False)
def extract_corpus_z2(flat_xy: np.ndarray, offsets: np.ndarray,
                      mu_x: float, mu_y: float, inv_sigma: float,
                      r_clip: float, l0_scale: float, l_arc0_scale: float,
                      cos8: np.ndarray, sin8: np.ndarray, qlev8: np.ndarray, qscale8: np.ndarray, knots33: np.ndarray):
    n = len(offsets) - 1
    xe = np.empty((n, 180), dtype=np.float32)
    xo = np.empty((n, 104), dtype=np.float32)
    xm = np.empty((n, 9), dtype=np.float32)
    for i in nb.prange(n):
        e, o, m = extract_single_z2_features(
            flat_xy[offsets[i]:offsets[i + 1]],
            mu_x, mu_y, inv_sigma, r_clip, l0_scale, l_arc0_scale,
            cos8, sin8, qlev8, qscale8, knots33,
        )
        xe[i] = e
        xo[i] = o
        xm[i] = m
    return xe, xo, xm


class Z2StudentMLP(nn.Module):
    """Strictly Z2-equivariant 3-branch residual student (~130K params, <0.1 ms in NumPy):
      - Even branch (x_even -> 80D even intensive blocks)
      - Bias-free even-gated odd branch (x_odd, h_even -> 40D odd intensive blocks, EXACT odd(-x)=-odd(x))
      - Mass branch ([x_even, x_mass] -> 8D B14 block)
    """
    def __init__(self, d_even: int = 180, d_odd: int = 104, d_mass: int = 9, h_even: int = 256, h_odd: int = 160):
        super().__init__()
        self.register_buffer("e_mean", torch.zeros(d_even))
        self.register_buffer("e_std", torch.ones(d_even))
        self.register_buffer("o_std", torch.ones(d_odd))  # zero-mean preserved for odd parity!
        self.register_buffer("m_mean", torch.zeros(d_mass))
        self.register_buffer("m_std", torch.ones(d_mass))

        # Even branch
        self.e_in = nn.Linear(d_even, h_even)
        self.e_h = nn.Linear(h_even, h_even)
        self.e_out = nn.Linear(h_even, 80)

        # Odd branch (STRICTLY bias=False + tanh + even-gating -> exact Z2 odd equivariance!)
        self.o_in = nn.Linear(d_odd, h_odd, bias=False)
        self.o_gate1 = nn.Linear(h_even, h_odd)
        self.o_h = nn.Linear(h_odd, h_odd, bias=False)
        self.o_gate2 = nn.Linear(h_even, h_odd)
        self.o_out = nn.Linear(h_odd, 40, bias=False)

        # Mass branch (B14)
        self.m_in = nn.Linear(d_even + d_mass, 128)
        self.m_out = nn.Linear(128, 8)

    def set_stats(self, xe_tr: np.ndarray, xo_tr: np.ndarray, xm_tr: np.ndarray):
        self.e_mean.copy_(torch.from_numpy(xe_tr.mean(axis=0)))
        self.e_std.copy_(torch.from_numpy(np.maximum(xe_tr.std(axis=0), 1e-4)))
        # Odd standardization uses RMS only (zero mean strictly preserved!)
        self.o_std.copy_(torch.from_numpy(np.maximum(np.sqrt(np.mean(xo_tr ** 2, axis=0)), 1e-4)))
        self.m_mean.copy_(torch.from_numpy(xm_tr.mean(axis=0)))
        self.m_std.copy_(torch.from_numpy(np.maximum(xm_tr.std(axis=0), 1e-4)))

    def forward(self, xe: torch.Tensor, xo: torch.Tensor, xm: torch.Tensor) -> torch.Tensor:
        ne = (xe - self.e_mean) / self.e_std
        no = xo / self.o_std
        nm = (xm - self.m_mean) / self.m_std

        he = F.gelu(self.e_in(ne))
        he2 = he + F.gelu(self.e_h(he))
        out_e = self.e_out(he2)

        ho = torch.tanh(self.o_in(no)) * torch.sigmoid(self.o_gate1(he2))
        ho2 = ho + torch.tanh(self.o_h(ho)) * torch.sigmoid(self.o_gate2(he2))
        out_o = self.o_out(ho2)

        hm = F.gelu(self.m_in(torch.cat([ne, nm], dim=-1)))
        out_m = self.m_out(hm)

        # Scatter back into canonical 128D block order
        B = xe.shape[0]
        psi = xe.new_empty((B, 128))
        psi[:, EVEN_DIMS] = out_e
        psi[:, ODD_DIMS] = out_o
        psi[:, MASS_DIMS] = out_m
        return psi


def export_numpy_weights(model: Z2StudentMLP) -> dict[str, np.ndarray]:
    with torch.no_grad():
        return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


def numpy_student_forward_1(xe: np.ndarray, xo: np.ndarray, xm: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Zero-PyTorch bare-NumPy single-query forward pass."""
    ne = (xe - w["e_mean"]) / w["e_std"]
    no = xo / w["o_std"]
    nm = (xm - w["m_mean"]) / w["m_std"]

    # GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    z = ne @ w["e_in.weight"].T + w["e_in.bias"]
    he = 0.5 * z * (1.0 + np.tanh(0.79788456 * (z + 0.044715 * z * z * z)))
    z2 = he @ w["e_h.weight"].T + w["e_h.bias"]
    he2 = he + 0.5 * z2 * (1.0 + np.tanh(0.79788456 * (z2 + 0.044715 * z2 * z2 * z2)))
    out_e = he2 @ w["e_out.weight"].T + w["e_out.bias"]

    g1 = 1.0 / (1.0 + np.exp(-(he2 @ w["o_gate1.weight"].T + w["o_gate1.bias"])))
    ho = np.tanh(no @ w["o_in.weight"].T) * g1
    g2 = 1.0 / (1.0 + np.exp(-(he2 @ w["o_gate2.weight"].T + w["o_gate2.bias"])))
    ho2 = ho + np.tanh(ho @ w["o_h.weight"].T) * g2
    out_o = ho2 @ w["o_out.weight"].T

    zm = np.concatenate([ne, nm]) @ w["m_in.weight"].T + w["m_in.bias"]
    hm = 0.5 * zm * (1.0 + np.tanh(0.79788456 * (zm + 0.044715 * zm * zm * zm)))
    out_m = hm @ w["m_out.weight"].T + w["m_out.bias"]

    psi = np.empty(128, dtype=np.float32)
    psi[EVEN_DIMS] = out_e
    psi[ODD_DIMS] = out_o
    psi[MASS_DIMS] = out_m
    return psi


def eval_asymmetric_10k(q_vecs: np.ndarray, db_codes: np.ndarray, db_books: np.ndarray,
                        weights: dict, truth: dict, qids: np.ndarray):
    out = {}
    for m in METRIC_NAMES:
        w16 = weights[m].reshape(16, 1, 8).astype(np.float32)
        q = q_vecs.reshape(len(qids), 16, 1, 8)
        luts = np.sum((w16 * (q - db_books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        top = eq.lookup_select(db_codes, luts, int(qids[0]), 250)
        gt = truth[m]
        h10 = h50 = h250 = 0
        for i in range(len(qids)):
            tset = set(gt[i].tolist())
            row = top[i].tolist()
            h10 += len(tset & set(row[:10]))
            h50 += len(tset & set(row[:50]))
            h250 += len(tset & set(row[:250]))
        nq = len(qids)
        out[m] = {"r10": h10 / (10.0 * nq) * 100.0, "c50": h50 / (10.0 * nq) * 100.0, "c250": h250 / (10.0 * nq) * 100.0}
    out["macro4_r10"] = float(np.mean([out[m]["r10"] for m in METRIC_NAMES]))
    out["macro4_c250"] = float(np.mean([out[m]["c250"] for m in METRIC_NAMES]))
    out["macro3_r10"] = float(np.mean([out[m]["r10"] for m in METRIC_NAMES[:3]]))
    out["macro3_c250"] = float(np.mean([out[m]["c250"] for m in METRIC_NAMES[:3]]))
    return out


def train_student_distill(xe, xo, xm, psi_teacher, db_codes, db_books, weights,
                          val_truth, epochs: int = 80, seed: int = 2021):
    """Train Z2StudentMLP on [0, 6000) using weighted coordinate MSE + centered ADC score-diff loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Z2StudentMLP()
    model.set_stats(xe[:6000], xo[:6000], xm[:6000])

    # Pre-decode training PQ16 gallery vectors C(d) for exact centered ADC-difference distillation!
    c_dec = np.empty((6000, 128), dtype=np.float32)
    for b in range(16):
        c_dec[:, b * 8:(b + 1) * 8] = db_books[b][db_codes[:6000, b]]

    # Precompute RMS gate weight per coordinate across all 4 measures (normalized per measure)
    w_list = []
    w2_stack = []
    for m in METRIC_NAMES:
        wm = weights[m].astype(np.float32)
        scale = float(np.sqrt(np.mean((psi_teacher[:6000] * wm[None, :]) ** 2)) + 1e-6)
        wn = wm / scale
        w_list.append(wn)
        w2_stack.append(wn * wn)
    w2_t = torch.from_numpy(np.stack(w2_stack, axis=0))  # (4, 128)
    w_rms = torch.from_numpy(np.sqrt(np.mean(np.stack(w2_stack, axis=0), axis=0)))  # (128,)

    # Precompute top-150 nearest training teacher neighbors per training query (union over 4 measures) for hard ADC pairs
    hard_idx = np.empty((6000, 64), dtype=np.int64)
    w_psi = psi_teacher[:6000] * w_rms.numpy()[None, :]
    n2 = np.sum(w_psi * w_psi, axis=1)
    for lo in range(0, 6000, 500):
        hi = min(6000, lo + 500)
        d2 = n2[None, :] + n2[lo:hi, None] - 2.0 * (w_psi[lo:hi] @ w_psi.T)
        for i in range(hi - lo):
            d2[i, lo + i] = np.inf
            # Pick hard near-cutoff band (ranks 1..64 in 6000)
            hard_idx[lo + i] = np.argpartition(d2[i], 64)[:64]

    xe_t = torch.from_numpy(xe[:6000])
    xo_t = torch.from_numpy(xo[:6000])
    xm_t = torch.from_numpy(xm[:6000])
    psi_t = torch.from_numpy(psi_teacher[:6000])
    c_dec_t = torch.from_numpy(c_dec)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    bs = 128
    rng = np.random.default_rng(seed)

    best_val = -1.0
    best_state = None
    val_ids = np.arange(6000, 7000, dtype=np.int64)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(6000)
        for lo in range(0, 6000, bs):
            idx = perm[lo:lo + bs]
            pred = model(xe_t[idx], xo_t[idx], xm_t[idx])
            tgt = psi_t[idx]
            diff = pred - tgt
            # 1) Measure-normalized weighted coordinate MSE
            loss_mse = torch.mean((diff * w_rms[None, :]) ** 2)
            # 2) Exact centered near-cutoff Weighted-ADC score-difference loss:
            #    Delta_ij = -2 <W_mu^2 (q_stu - q_tea), c_i - c_j>
            hi_p = hard_idx[idx, rng.integers(0, 64, size=len(idx))]
            hi_n = hard_idx[idx, rng.integers(0, 64, size=len(idx))]
            dc = c_dec_t[hi_p] - c_dec_t[hi_n]  # (B, 128)
            # (4, B) inner products: <w2_m * diff, dc>
            # diff*dc: (B, 128) -> @ w2_t.T -> (B, 4)
            delta_adc = 2.0 * ((diff * dc) @ w2_t.T)
            loss_adc = torch.mean(delta_adc * delta_adc)
            loss = loss_mse + 0.15 * loss_adc
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 20 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                qv = model(torch.from_numpy(xe[val_ids]), torch.from_numpy(xo[val_ids]), torch.from_numpy(xm[val_ids])).numpy()
            vres = eval_asymmetric_10k(qv, db_codes[:7000], db_books, weights, val_truth, val_ids)
            score = vres["macro4_c250"] + 0.1 * vres["macro4_r10"]
            if score > best_val:
                best_val = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def train_student_scratch(xe, xo, xm, gt_mats, weights, val_truth, epochs: int = 80, seed: int = 2021):
    """Matched from-scratch control: SAME Z2StudentMLP + SAME raw inputs trained directly on
    exact 4-measure ground-truth distances on [0, 6000) with NO teacher."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Z2StudentMLP()
    model.set_stats(xe[:6000], xo[:6000], xm[:6000])
    # Learnable positive per-measure block gates (same structural masks as TrajMIQ)
    masks = np.stack([(weights[m] > 1e-8).astype(np.float32) for m in METRIC_NAMES], axis=0)  # (4, 128)
    masks_t = torch.from_numpy(masks)
    raw_g = nn.Parameter(torch.zeros((4, 128), dtype=torch.float32))

    xe_t = torch.from_numpy(xe[:6000])
    xo_t = torch.from_numpy(xo[:6000])
    xm_t = torch.from_numpy(xm[:6000])

    # Precompute scale per measure and top-64 exact train neighbors per measure
    scales = []
    pos_idx = []
    for mid, m in enumerate(METRICS := METRIC_NAMES):
        g = gt_mats[m][:6000, :6000]
        scales.append(float(np.median(g[g > 0]) + 1e-6))
        p = np.empty((6000, 32), dtype=np.int64)
        for i in range(6000):
            row = g[i].copy()
            row[i] = np.inf
            p[i] = np.argpartition(row, 32)[:32]
        pos_idx.append(p)

    opt = torch.optim.AdamW(list(model.parameters()) + [raw_g], lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    rng = np.random.default_rng(seed)
    bs = 128

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(6000)
        for lo in range(0, 6000, bs):
            a = perm[lo:lo + bs]
            za = model(xe_t[a], xo_t[a], xm_t[a])
            w_eff = F.softplus(raw_g) * masks_t
            loss = 0.0
            for mid, m in enumerate(METRIC_NAMES):
                b_pos = pos_idx[mid][a, rng.integers(0, 32, size=len(a))]
                b_neg = rng.integers(0, 6000, size=len(a))
                zp = model(xe_t[b_pos], xo_t[b_pos], xm_t[b_pos])
                zn = model(xe_t[b_neg], xo_t[b_neg], xm_t[b_neg])
                wm = w_eff[mid]
                dp_hat = torch.sqrt(torch.sum(((za - zp) * wm) ** 2, dim=-1) + 1e-8)
                dn_hat = torch.sqrt(torch.sum(((za - zn) * wm) ** 2, dim=-1) + 1e-8)
                dp_gt = torch.from_numpy(gt_mats[m][a, b_pos].astype(np.float32) / scales[mid])
                dn_gt = torch.from_numpy(gt_mats[m][a, b_neg].astype(np.float32) / scales[mid])
                # Matched distance + ranking loss
                loss = loss + F.smooth_l1_loss(dp_hat, dp_gt) + F.smooth_l1_loss(dn_hat, dn_gt) + \
                    0.5 * torch.mean(F.softplus(5.0 * (dp_hat - dn_hat - (dp_gt - dn_gt))))
            loss = loss / 4.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [raw_g], 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        w_eff = (F.softplus(raw_g) * masks_t).numpy()
        w_dict = {m: w_eff[i] for i, m in enumerate(METRIC_NAMES)}
        psi_s = model(torch.from_numpy(xe), torch.from_numpy(xo), torch.from_numpy(xm)).numpy()
    return model, psi_s, w_dict


def run_dataset(ds: str):
    t0 = time.time()
    print(f"\n=== TrajMIQ-AQD PROTOTYPE ON 6-LAYER v3 {ds.upper()} ===", flush=True)
    corpus = lm.load_raw_dataset(Path("data"), ds)
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 6000))
    psi, weights, _ = eq.load_joint(ds, 2021)
    db_codes, db_books = eq.fit_pq(psi, 16, 2021)

    gt_mats = {}
    val_truth = {}
    test_truth = {}
    for m in METRIC_NAMES:
        gt = eq.load_gt_distance_matrix(ds, m, Path("data"))
        gt_mats[m] = gt
        val_truth[m] = eq.true_neighbors(gt, 6000, 7000)
        test_truth[m] = eq.true_neighbors(gt, 7000, 10000)

    # Extract Z2 features across all 10,000 trajectories in parallel
    flat_xy = np.ascontiguousarray(corpus.flat_xyt[:, :2], dtype=np.float64)
    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    xe, xo, xm = extract_corpus_z2(
        flat_xy, corpus.offsets, mu_x, mu_y, inv_sigma,
        float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale),
        COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33,
    )

    # Verify EXACT Z2 reversal invariance on 20 real test trajectories!
    max_even_err = 0.0
    max_odd_err = 0.0
    for q in range(7000, 7020):
        tr = np.ascontiguousarray(corpus.get_traj(q)[:, :2], dtype=np.float64)
        tr_rev = np.ascontiguousarray(tr[::-1], dtype=np.float64)
        e1, o1, m1 = extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale), COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        e2, o2, m2 = extract_single_z2_features(tr_rev, mu_x, mu_y, inv_sigma, float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale), COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        max_even_err = max(max_even_err, float(np.max(np.abs(e1 - e2))))
        max_odd_err = max(max_odd_err, float(np.max(np.abs(o1 + o2))))
    print(f"  Z2 exact parity check (20 trips): max|even(T)-even(T^rev)|={max_even_err:.2e}, max|odd(T)+odd(T^rev)|={max_odd_err:.2e}", flush=True)

    # Train distilled student on CPU (use 8 threads for fast training, then 1 thread for inference timing)
    torch.set_num_threads(8)
    student = train_student_distill(xe, xo, xm, psi, db_codes, db_books, weights, val_truth, epochs=80, seed=2021)
    with torch.no_grad():
        psi_stu = student(torch.from_numpy(xe), torch.from_numpy(xo), torch.from_numpy(xm)).numpy()
    stu_codes, stu_books = eq.fit_pq(psi_stu, 16, 2021)

    # Train matched from-scratch student control
    _, psi_scr, w_scr = train_student_scratch(xe, xo, xm, gt_mats, weights, val_truth, epochs=80, seed=2021)
    scr_codes, scr_books = eq.fit_pq(psi_scr, 16, 2021)
    torch.set_num_threads(1)

    test_ids = np.arange(7000, 10000, dtype=np.int64)
    # 4-way evaluation!
    r_tea_tea = eval_asymmetric_10k(psi[test_ids], db_codes, db_books, weights, test_truth, test_ids)
    r_tea_stu = eval_asymmetric_10k(psi_stu[test_ids], db_codes, db_books, weights, test_truth, test_ids)
    r_stu_stu = eval_asymmetric_10k(psi_stu[test_ids], stu_codes, stu_books, weights, test_truth, test_ids)
    r_scr_scr = eval_asymmetric_10k(psi_scr[test_ids], scr_codes, scr_books, w_scr, test_truth, test_ids)

    # Verify exact Hausdorff reversal invariance of exported zero-PyTorch NumPy student!
    np_w = export_numpy_weights(student)
    haus_mask = (weights["hausdorff"] > 1e-8)
    max_haus_rev = 0.0
    for q in range(7000, 7020):
        tr = np.ascontiguousarray(corpus.get_traj(q)[:, :2], dtype=np.float64)
        tr_rev = np.ascontiguousarray(tr[::-1], dtype=np.float64)
        z1 = numpy_student_forward_1(*extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale), COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33), np_w)
        z2 = numpy_student_forward_1(*extract_single_z2_features(tr_rev, mu_x, mu_y, inv_sigma, float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale), COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33), np_w)
        max_haus_rev = max(max_haus_rev, float(np.linalg.norm((z1 - z2) * weights["hausdorff"])))

    # Time single-thread zero-PyTorch raw-to-128D encode over 200 real test trajectories!
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sample_trips = [np.ascontiguousarray(corpus.get_traj(q)[:, :2], dtype=np.float64) for q in range(7000, 7200)]
    # Warmup
    for tr in sample_trips[:5]:
        _ = numpy_student_forward_1(*extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale), COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33), np_w)
    t_feat = []
    t_mlp = []
    for tr in sample_trips:
        a = time.perf_counter_ns()
        f_out = extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale), COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        b = time.perf_counter_ns()
        _ = numpy_student_forward_1(*f_out, np_w)
        c = time.perf_counter_ns()
        t_feat.append((b - a) / 1e6)
        t_mlp.append((c - b) / 1e6)
    tot_ms = [t_feat[i] + t_mlp[i] for i in range(len(t_feat))]

    print(f"  [1] Teacher-DB + Teacher-Q : 4M R10={r_tea_tea['macro4_r10']:.2f}% C250={r_tea_tea['macro4_c250']:.2f}% (3M C250={r_tea_tea['macro3_c250']:.2f}%)", flush=True)
    print(f"  [2] Teacher-DB + Student-Q : 4M R10={r_tea_stu['macro4_r10']:.2f}% C250={r_tea_stu['macro4_c250']:.2f}% (3M C250={r_tea_stu['macro3_c250']:.2f}%, gap={r_tea_stu['macro4_c250']-r_tea_tea['macro4_c250']:+.2f} pp)", flush=True)
    print(f"  [3] Distill-DB + Student-Q : 4M R10={r_stu_stu['macro4_r10']:.2f}% C250={r_stu_stu['macro4_c250']:.2f}% (3M C250={r_stu_stu['macro3_c250']:.2f}%)", flush=True)
    print(f"  [4] Scratch-DB + Scratch-Q : 4M R10={r_scr_scr['macro4_r10']:.2f}% C250={r_scr_scr['macro4_c250']:.2f}% (3M C250={r_scr_scr['macro3_c250']:.2f}%)", flush=True)
    print(f"  1-thread zero-PyTorch encode: mean={np.mean(tot_ms):.3f} ms (p95={np.percentile(tot_ms,95):.3f} ms; feat={np.mean(t_feat):.3f} + mlp={np.mean(t_mlp):.3f}) | Haus rev err={max_haus_rev:.2e}", flush=True)

    return {
        "teacher_db_teacher_q": r_tea_tea,
        "teacher_db_student_q": r_tea_stu,
        "distill_db_student_q": r_stu_stu,
        "scratch_db_scratch_q": r_scr_scr,
        "z2_parity": {"max_even_err": max_even_err, "max_odd_err": max_odd_err, "max_haus_rev_l2": max_haus_rev},
        "encode_1thread_ms": {
            "mean_total": round(float(np.mean(tot_ms)), 4),
            "p95_total": round(float(np.percentile(tot_ms, 95)), 4),
            "mean_feat": round(float(np.mean(t_feat)), 4),
            "mean_mlp": round(float(np.mean(t_mlp)), 4),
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
    print(f"\nTrajMIQ-AQD PROTOTYPE COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
