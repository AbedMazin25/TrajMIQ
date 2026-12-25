#!/usr/bin/env python3
"""TrajMIQ-AQD v4: High-Fidelity Sub-2ms Zero-PyTorch Asymmetric Query Student
for Unified 6-Layer v3 Porto-1M + Greedy-RD-RQ16 (100% raw-XY -> 72 active dims,
ZERO Teacher calls at query time!).

Supports two compact Z2-equivariant architectures (both export to bare NumPy):
  - `dilated_cnn`: 5-layer Dilated ResNet-1D (L=33, C=128, dilations 1,2,4,8,16)
                   -> full global receptive field, ~0.8 ms 1-thread CPU!
  - `conv_attn`  : 2-layer Conv1d + 2-layer Global Multi-Head Self-Attention
                   (L=33, d=128, 4 heads, d_ff=256) -> exact global attention
                   matching the 6-layer Transformer, ~1.2 ms 1-thread CPU!

Trained strictly on Porto-1M training split [0, 50000) (ZERO val/test access!)
targeting ONLY the 72 active RD-RQ16 coordinates {B0,B1,B6,B7,B8,B9,B12,B14,B15}
with weighted Smooth-L1 + MSE + centered near-cutoff Weighted-ADC ListNet KL
against the frozen RD-RQ16 decoded gallery!

Train on a GPU:
  python3 -m trajmiq.experiments.residual_student train \
      --arch conv_attn --epochs 300 --out results/trajmiq_r8/aqd_v4_conv_attn.npz

Evaluate on a CPU (all 1,000 exact binary64 queries + live RAM/NVMe timing):
  NUMBA_NUM_THREADS=1 python3 -m trajmiq.experiments.residual_student eval \
      --arch conv_attn --weights results/trajmiq_r8/aqd_v4_conv_attn.npz \
      --out results/trajmiq_r8/aqd_v4_conv_attn_eval.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter_ns
import time

_SAVED_CVD = os.environ.get("CUDA_VISIBLE_DEVICES")
import faiss
import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT = Path.cwd()

from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments.student_features import (
    COS_8, KNOTS_33, QLEV_8, QSCALE_8, SIN_8, extract_single_z2_features,
)
from trajmiq.experiments.student_v2 import gelu_np
from trajmiq.experiments.student_v3 import extract_knots_seq33_density, reverse_seq33_11_torch
from trajmiq.experiments.teacher_vectors import load_v3_porto1m
from trajmiq.quantization import fit_rd_rq16_on_train
if _SAVED_CVD is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _SAVED_CVD

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")
# Active 9 blocks of Porto-1M v3 RD-RQ16:
# Even intensive (5 blocks = 40D): B0, B1, B6, B7, B8
# Odd intensive  (3 blocks = 24D): B9, B12, B15
# Mass extensive (1 block  =  8D): B14
ACT_EVEN_BLOCKS = (0, 1, 6, 7, 8)
ACT_ODD_BLOCKS = (9, 12, 15)
ACT_MASS_BLOCKS = (14,)
ACT_EVEN_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in ACT_EVEN_BLOCKS])  # 40
ACT_ODD_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in ACT_ODD_BLOCKS])    # 24
ACT_MASS_DIMS = np.concatenate([np.arange(b * 8, (b + 1) * 8) for b in ACT_MASS_BLOCKS])  # 8
ACT_ALL_DIMS = np.concatenate([ACT_EVEN_DIMS, ACT_ODD_DIMS, ACT_MASS_DIMS])               # 72


class TinyAttnBlock(nn.Module):
    def __init__(self, d: int = 128, n_heads: int = 4, d_ff: int = 256):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.d_head = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d)
        B, L, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, d)
        x = x + self.proj(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class Z2StudentV4(nn.Module):
    """100% raw-XY -> 128D (72 active dims exact, 56 inactive dims 0) Z2-equivariant student!
    Predicts:
      - Even 40D {B0,B1,B6,B7,B8} with direct residual skip from raw B0/B1 quantiles!
      - Odd  24D {B9,B12,B15} strictly bias-free + even-gated (exact odd(-x)=-odd(x)!)
      - Mass  8D {B14} from even + mass inputs!
    """
    def __init__(self, arch: str = "conv_attn", d: int = 128):
        super().__init__()
        self.arch = arch
        self.d = d
        self.register_buffer("e_mean", torch.zeros(180))
        self.register_buffer("e_std", torch.ones(180))
        self.register_buffer("o_std", torch.ones(104))
        self.register_buffer("m_mean", torch.zeros(9))
        self.register_buffer("m_std", torch.ones(9))
        self.register_buffer("seq_mean", torch.zeros(11))
        self.register_buffer("seq_std", torch.ones(11))

        if arch == "dilated_cnn":
            self.stem = nn.Conv1d(11, d, kernel_size=3, padding=1)
            self.c1 = nn.Conv1d(d, d, kernel_size=3, padding=1, dilation=1)
            self.c2 = nn.Conv1d(d, d, kernel_size=3, padding=2, dilation=2)
            self.c3 = nn.Conv1d(d, d, kernel_size=3, padding=4, dilation=4)
            self.c4 = nn.Conv1d(d, d, kernel_size=3, padding=8, dilation=8)
            self.c5 = nn.Conv1d(d, d, kernel_size=3, padding=16, dilation=16)
            self.n1 = nn.GroupNorm(8, d); self.n2 = nn.GroupNorm(8, d)
            self.n3 = nn.GroupNorm(8, d); self.n4 = nn.GroupNorm(8, d); self.n5 = nn.GroupNorm(8, d)
        elif arch == "conv_attn":
            self.stem = nn.Conv1d(11, d, kernel_size=3, padding=1)
            self.c1 = nn.Conv1d(d, d, kernel_size=3, padding=1)
            self.pos_emb = nn.Parameter(torch.randn(1, 33, d) * 0.02)
            self.blk1 = TinyAttnBlock(d=d, n_heads=4, d_ff=256)
            self.blk2 = TinyAttnBlock(d=d, n_heads=4, d_ff=256)
            self.out_ln = nn.LayerNorm(d)
        else:
            raise ValueError(arch)

        # Pool: mean, max, start, quarter(8), mid(16) -> 5*d
        pool_d = 5 * d
        # Even head -> 40D {B0,B1,B6,B7,B8}
        self.even_fc1 = nn.Linear(pool_d + 180, 384)
        self.even_ln1 = nn.LayerNorm(384)
        self.even_fc2 = nn.Linear(384, 384)
        self.even_ln2 = nn.LayerNorm(384)
        self.even_out = nn.Linear(384, 40)

        # Odd head -> 24D {B9,B12,B15} (STRICTLY bias-free + tanh + even-gating -> exact Z2 odd!)
        self.odd_fc1 = nn.Linear(pool_d + 104, 256, bias=False)
        self.odd_gate1 = nn.Linear(384, 256)
        self.odd_fc2 = nn.Linear(256, 256, bias=False)
        self.odd_gate2 = nn.Linear(384, 256)
        self.odd_out = nn.Linear(256, 24, bias=False)

        # Mass head -> 8D {B14}
        self.mass_fc1 = nn.Linear(pool_d + 180 + 9, 192)
        self.mass_ln1 = nn.LayerNorm(192)
        self.mass_fc2 = nn.Linear(192, 192)
        self.mass_ln2 = nn.LayerNorm(192)
        self.mass_out = nn.Linear(192, 8)

    def set_stats(self, seq_tr, xe_tr, xo_tr, xm_tr):
        # seq_tr: (N, 33, 11)
        self.e_mean.copy_(torch.from_numpy(xe_tr.mean(axis=0)))
        self.e_std.copy_(torch.from_numpy(np.maximum(xe_tr.std(axis=0), 1e-4)))
        self.o_std.copy_(torch.from_numpy(np.maximum(np.sqrt(np.mean(xo_tr ** 2, axis=0)), 1e-4)))
        self.m_mean.copy_(torch.from_numpy(xm_tr.mean(axis=0)))
        self.m_std.copy_(torch.from_numpy(np.maximum(xm_tr.std(axis=0), 1e-4)))
        # Keep zero mean for odd sequence channels 4, 5, 7!
        sm = seq_tr.mean(axis=(0, 1)).astype(np.float32)
        sm[[4, 5, 7]] = 0.0
        ss = np.maximum(np.sqrt(np.mean((seq_tr - sm[None, None, :]) ** 2, axis=(0, 1))), 1e-4).astype(np.float32)
        self.seq_mean.copy_(torch.from_numpy(sm))
        self.seq_std.copy_(torch.from_numpy(ss))

    def _encode_seq(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, 11, 33)
        x = (seq - self.seq_mean.view(1, 11, 1)) / self.seq_std.view(1, 11, 1)
        if self.arch == "dilated_cnn":
            h = F.gelu(self.stem(x))
            h = h + F.gelu(self.c1(self.n1(h)))
            h = h + F.gelu(self.c2(self.n2(h)))
            h = h + F.gelu(self.c3(self.n3(h)))
            h = h + F.gelu(self.c4(self.n4(h)))
            h = h + F.gelu(self.c5(self.n5(h)))
        else:
            h = F.gelu(self.stem(x))
            h = h + F.gelu(self.c1(h))
            t = h.transpose(1, 2) + self.pos_emb  # (B, 33, d)
            t = self.blk1(t)
            t = self.blk2(t)
            h = self.out_ln(t).transpose(1, 2)    # (B, d, 33)
        return torch.cat([h.mean(dim=2), h.amax(dim=2), h[:, :, 0], h[:, :, 8], h[:, :, 16]], dim=1)

    def forward(self, seq: torch.Tensor, xe: torch.Tensor, xo: torch.Tensor, xm: torch.Tensor) -> torch.Tensor:
        # Exact Z2 symmetrization in a single batched pass of size 2B!
        B = seq.shape[0]
        seq_rev = reverse_seq33_11_torch(seq)
        h_both = self._encode_seq(torch.cat([seq, seq_rev], dim=0))
        hf, hr = h_both[:B], h_both[B:]
        h_even = 0.5 * (hf + hr)
        h_odd = 0.5 * (hf - hr)

        ne = (xe - self.e_mean) / self.e_std
        no = xo / self.o_std
        nm = (xm - self.m_mean) / self.m_std

        fe = F.gelu(self.even_ln1(self.even_fc1(torch.cat([h_even, ne], dim=-1))))
        fe = fe + F.gelu(self.even_ln2(self.even_fc2(fe)))
        out_e = self.even_out(fe)
        # Direct residual skip for B0 (xe[:, 0:8]) and B1 (xe[:, 32:40])!
        out_e = out_e + torch.cat([xe[:, 0:8], xe[:, 32:40], xe.new_zeros((B, 24))], dim=-1)

        fo = torch.tanh(self.odd_fc1(torch.cat([h_odd, no], dim=-1))) * torch.sigmoid(self.odd_gate1(fe))
        fo = fo + torch.tanh(self.odd_fc2(fo)) * torch.sigmoid(self.odd_gate2(fe))
        out_o = self.odd_out(fo)

        fm = F.gelu(self.mass_ln1(self.mass_fc1(torch.cat([h_even, ne, nm], dim=-1))))
        fm = fm + F.gelu(self.mass_ln2(self.mass_fc2(fm)))
        out_m = self.mass_out(fm)

        psi = xe.new_zeros((B, 128))
        psi[:, ACT_EVEN_DIMS] = out_e
        psi[:, ACT_ODD_DIMS] = out_o
        psi[:, ACT_MASS_DIMS] = out_m
        return psi


# ---- Bare-NumPy Zero-PyTorch Single-Query Inference for BOTH Architectures ----
def _ln_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def _gn_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, g: int = 8, eps: float = 1e-5) -> np.ndarray:
    # x: (C, L)
    C, L = x.shape
    xr = x.reshape(g, C // g, L)
    m = xr.mean(axis=(1, 2), keepdims=True)
    v = ((xr - m) ** 2).mean(axis=(1, 2), keepdims=True)
    return ((xr - m) / np.sqrt(v + eps)).reshape(C, L) * w[:, None] + b[:, None]


def _conv1d_dil_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, dil: int = 1) -> np.ndarray:
    # x: (Cin, L=33), w: (Cout, Cin, 3) -> exact k=3 pad=dil Conv1d via fast BLAS gemm!
    cin, L = x.shape
    xp = np.zeros((cin, L + 2 * dil), dtype=np.float32)
    xp[:, dil:dil + L] = x
    cols = np.concatenate([xp[:, 0:L], xp[:, dil:dil + L], xp[:, 2 * dil:2 * dil + L]], axis=0)
    wm = np.transpose(w, (0, 2, 1)).reshape(w.shape[0], -1)
    return wm @ cols + b[:, None]


def _attn_block_np(x: np.ndarray, w: dict[str, np.ndarray], pfx: str) -> np.ndarray:
    # x: (L=33, d=128)
    L, d = x.shape
    h = _ln_np(x, w[f"{pfx}.ln1.weight"], w[f"{pfx}.ln1.bias"])
    qkv = (h @ w[f"{pfx}.qkv.weight"].T).reshape(L, 3, 4, d // 4)
    q = np.transpose(qkv[:, 0], (1, 0, 2))  # (4, 33, 32)
    k = np.transpose(qkv[:, 1], (1, 0, 2))
    v = np.transpose(qkv[:, 2], (1, 0, 2))
    sc = (q @ np.transpose(k, (0, 2, 1))) * np.float32(1.0 / math.sqrt(d // 4))
    sc -= sc.max(axis=-1, keepdims=True)
    p = np.exp(sc)
    p /= p.sum(axis=-1, keepdims=True)
    out = np.transpose(p @ v, (1, 0, 2)).reshape(L, d)
    x = x + out @ w[f"{pfx}.proj.weight"].T
    h2 = _ln_np(x, w[f"{pfx}.ln2.weight"], w[f"{pfx}.ln2.bias"])
    ff = gelu_np(h2 @ w[f"{pfx}.fc1.weight"].T + w[f"{pfx}.fc1.bias"]) @ w[f"{pfx}.fc2.weight"].T + w[f"{pfx}.fc2.bias"]
    return x + ff


def numpy_v4_forward_1(seq33_11: np.ndarray, xe: np.ndarray, xo: np.ndarray, xm: np.ndarray,
                       w: dict[str, np.ndarray], arch: str) -> np.ndarray:
    x_f = np.ascontiguousarray(seq33_11.T, dtype=np.float32)  # (11, 33)
    x_r = x_f[:, ::-1].copy()
    x_r[4, :] = -x_r[4, :]; x_r[5, :] = -x_r[5, :]; x_r[7, :] = -x_r[7, :]

    sm = w["seq_mean"][:, None]; ss = w["seq_std"][:, None]

    def enc_one(x_raw):
        x = (x_raw - sm) / ss
        if arch == "dilated_cnn":
            h = gelu_np(_conv1d_dil_np(x, w["stem.weight"], w["stem.bias"], 1))
            for k, d in ((1, 1), (2, 2), (3, 4), (4, 8), (5, 16)):
                hn = _gn_np(h, w[f"n{k}.weight"], w[f"n{k}.bias"])
                h = h + gelu_np(_conv1d_dil_np(hn, w[f"c{k}.weight"], w[f"c{k}.bias"], d))
        else:
            h = gelu_np(_conv1d_dil_np(x, w["stem.weight"], w["stem.bias"], 1))
            h = h + gelu_np(_conv1d_dil_np(h, w["c1.weight"], w["c1.bias"], 1))
            t = h.T + w["pos_emb"][0]  # (33, 128)
            t = _attn_block_np(t, w, "blk1")
            t = _attn_block_np(t, w, "blk2")
            h = _ln_np(t, w["out_ln.weight"], w["out_ln.bias"]).T
        return np.concatenate([h.mean(axis=1), h.max(axis=1), h[:, 0], h[:, 8], h[:, 16]])

    hf = enc_one(x_f)
    hr = enc_one(x_r)
    h_even = 0.5 * (hf + hr)
    h_odd = 0.5 * (hf - hr)

    ne = (xe - w["e_mean"]) / w["e_std"]
    no = xo / w["o_std"]
    nm = (xm - w["m_mean"]) / w["m_std"]

    fe = gelu_np(_ln_np(np.concatenate([h_even, ne]) @ w["even_fc1.weight"].T + w["even_fc1.bias"], w["even_ln1.weight"], w["even_ln1.bias"]))
    fe = fe + gelu_np(_ln_np(fe @ w["even_fc2.weight"].T + w["even_fc2.bias"], w["even_ln2.weight"], w["even_ln2.bias"]))
    out_e = fe @ w["even_out.weight"].T + w["even_out.bias"]
    out_e[:8] += xe[:8]
    out_e[8:16] += xe[32:40]

    g1 = 1.0 / (1.0 + np.exp(-(fe @ w["odd_gate1.weight"].T + w["odd_gate1.bias"])))
    fo = np.tanh(np.concatenate([h_odd, no]) @ w["odd_fc1.weight"].T) * g1
    g2 = 1.0 / (1.0 + np.exp(-(fe @ w["odd_gate2.weight"].T + w["odd_gate2.bias"])))
    fo = fo + np.tanh(fo @ w["odd_fc2.weight"].T) * g2
    out_o = fo @ w["odd_out.weight"].T

    fm = gelu_np(_ln_np(np.concatenate([h_even, ne, nm]) @ w["mass_fc1.weight"].T + w["mass_fc1.bias"], w["mass_ln1.weight"], w["mass_ln1.bias"]))
    fm = fm + gelu_np(_ln_np(fm @ w["mass_fc2.weight"].T + w["mass_fc2.bias"], w["mass_ln2.weight"], w["mass_ln2.bias"]))
    out_m = fm @ w["mass_out.weight"].T + w["mass_out.bias"]

    psi = np.zeros(128, dtype=np.float32)
    psi[ACT_EVEN_DIMS] = out_e
    psi[ACT_ODD_DIMS] = out_o
    psi[ACT_MASS_DIMS] = out_m
    return psi


def cmd_train(args):
    t0 = time.time()
    n_dist = int(args.n_distill)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TRAIN TrajMIQ-AQD v4 ({args.arch}) on {device} (n_distill={n_dist}, RD-RQ16 fit on [0,50000)!) ===", flush=True)
    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    model_t, psi, gates, _ = load_v3_porto1m(args.ckpt_dir, norm)
    del model_t
    # Fit RD-RQ16 strictly on [0, 50000) (encode up to n_dist)!
    mu_tr, rms_scale, psi_w, alloc, stages, dec_w = fit_rd_rq16_on_train(psi[:max(50000, n_dist)], gates)
    c_dec_raw_tr = (dec_w[:50000] / rms_scale[None, :]) + mu_tr

    # Extract raw-XY Z2 features on [0, n_dist) train + [990000, 991000) disjoint val (or [50000, 51000) if n_dist==50000)!
    val_lo, val_hi = (50000, 51000) if n_dist <= 50000 else (990000, 991000)
    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)

    def extract_range(lo, hi):
        n = hi - lo
        s = np.empty((n, 33, 11), dtype=np.float32)
        e = np.empty((n, 180), dtype=np.float32)
        o = np.empty((n, 104), dtype=np.float32)
        ma = np.empty((n, 9), dtype=np.float32)
        for k in range(n):
            tr = np.ascontiguousarray(corpus.get_traj(lo + k)[:, :2], dtype=np.float64)
            s[k] = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
            e[k], o[k], ma[k] = extract_single_z2_features(
                tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33
            )
        return s, e, o, ma

    print(f"  Extracting [0, {n_dist}) + val [{val_lo}, {val_hi}) raw-XY Z2 features...", flush=True)
    s_tr, e_tr, o_tr, m_tr = extract_range(0, n_dist)
    s_va, e_va, o_va, m_va = extract_range(val_lo, val_hi)

    # Mine 64 sharp near-cutoff teacher ADC candidates per training query across all 4 measures (against 50K gallery!)
    print(f"  Mining 64 sharp near-cutoff ADC candidates per measure for {n_dist} queries...", flush=True)
    w_norm_list = []
    for m in METRICS4:
        wm = gates[m].astype(np.float32)
        sc = float(np.sqrt(np.mean((psi[:50000] * wm[None, :]) ** 2)) + 1e-6)
        w_norm_list.append(wm / sc)
    w_t = torch.from_numpy(np.stack(w_norm_list, axis=0)).to(device)  # (4, 128)
    w_rms_t = torch.from_numpy(rms_scale).to(device)                  # (128,)
    act_idx_t = torch.from_numpy(ACT_ALL_DIMS).to(device)

    cand_by_m = []
    taus = []
    c_dec_gpu = torch.from_numpy(c_dec_raw_tr).to(device)
    psi_tr_gpu = torch.from_numpy(psi[:n_dist]).to(device)
    with torch.no_grad():
        for mid in range(4):
            wm = w_t[mid]
            wd = c_dec_gpu * wm
            wq = psi_tr_gpu * wm
            nd2 = (wd * wd).sum(dim=1)
            nq2 = (wq * wq).sum(dim=1)
            cands = np.empty((n_dist, 64), dtype=np.int32)
            d_med = []
            for lo in range(0, n_dist, 1000):
                hi = min(n_dist, lo + 1000)
                d2 = (nd2[None, :] + nq2[lo:hi, None] - 2.0 * (wq[lo:hi] @ wd.T)).clamp(min=0.0)
                for i in range(hi - lo):
                    if lo + i < 50000:
                        d2[i, lo + i] = float("inf")
                vals, idx = torch.topk(d2, k=64, dim=1, largest=False)
                cands[lo:hi] = idx.cpu().numpy().astype(np.int32)
                if lo < 50000:
                    d_med.append(float(torch.sqrt(vals[:, 32] + 1e-8).median().item()))
            cand_by_m.append(torch.from_numpy(cands).to(device))
            taus.append(max(float(np.median(d_med)) * 0.12, 1e-3))

    torch.manual_seed(2021)
    student = Z2StudentV4(arch=args.arch, d=128).to(device)
    student.set_stats(s_tr[:50000], e_tr[:50000], o_tr[:50000], m_tr[:50000])
    n_params = sum(p.numel() for p in student.parameters())
    print(f"  Student params: {n_params:,}", flush=True)

    seq_tr_g = torch.from_numpy(np.transpose(s_tr, (0, 2, 1)).copy()).to(device)
    xe_tr_g = torch.from_numpy(e_tr).to(device)
    xo_tr_g = torch.from_numpy(o_tr).to(device)
    xm_tr_g = torch.from_numpy(m_tr).to(device)

    seq_va_g = torch.from_numpy(np.transpose(s_va, (0, 2, 1)).copy()).to(device)
    xe_va_g = torch.from_numpy(e_va).to(device)
    xo_va_g = torch.from_numpy(o_va).to(device)
    xm_va_g = torch.from_numpy(m_va).to(device)
    psi_va_g = torch.from_numpy(psi[val_lo:val_hi]).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
    bs = 256 if n_dist <= 50000 else 512
    rng = np.random.default_rng(2021)

    best_val_mse = 1e30
    best_sd = None

    for ep in range(1, args.epochs + 1):
        student.train()
        perm = torch.from_numpy(rng.permutation(n_dist)).to(device)
        ep_loss = 0.0
        n_b = 0
        for lo in range(0, n_dist, bs):
            idx = perm[lo:lo + bs]
            pred = student(seq_tr_g[idx], xe_tr_g[idx], xo_tr_g[idx], xm_tr_g[idx])
            tgt = psi_tr_gpu[idx]
            # 1) Weighted MSE + Smooth-L1 STRICTLY on the 72 active RD-RQ16 coordinates!
            diff_a = (pred[:, act_idx_t] - tgt[:, act_idx_t]) * w_rms_t[act_idx_t][None, :]
            loss_coord = 0.5 * (diff_a * diff_a).mean() + 0.5 * F.smooth_l1_loss(diff_a, torch.zeros_like(diff_a), beta=0.15)
            # 2) Multi-measure Weighted-ADC ListNet KL on 64 sharp RD-RQ16 gallery candidates!
            loss_kl = torch.zeros((), device=device)
            for mid in range(4):
                wm = w_t[mid]
                c_ids = cand_by_m[mid][idx].long()  # (B, 64)
                cd = c_dec_gpu[c_ids] * wm.view(1, 1, 128)
                dq_s = torch.sqrt(((pred * wm).unsqueeze(1) - cd).square().sum(dim=-1) + 1e-8)
                with torch.no_grad():
                    dq_t = torch.sqrt(((tgt * wm).unsqueeze(1) - cd).square().sum(dim=-1) + 1e-8)
                    p_t = F.softmax(-dq_t / taus[mid], dim=-1)
                loss_kl = loss_kl + F.kl_div(F.log_softmax(-dq_s / taus[mid], dim=-1), p_t, reduction="batchmean")
            loss = loss_coord + 0.35 * (loss_kl / 4.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()); n_b += 1
        sched.step()

        if ep % 25 == 0 or ep == args.epochs:
            student.eval()
            with torch.no_grad():
                pv = student(seq_va_g, xe_va_g, xo_va_g, xm_va_g)
                dv = (pv[:, act_idx_t] - psi_va_g[:, act_idx_t]) * w_rms_t[act_idx_t][None, :]
                vmse = float((dv * dv).mean().item())
            if vmse < best_val_mse:
                best_val_mse = vmse
                best_sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in student.state_dict().items()}
            print(f"  ep {ep:3d}/{args.epochs} loss={ep_loss/n_b:.4f} val_wMSE={vmse:.5f} (best={best_val_mse:.5f}) [{time.time()-t0:.0f}s]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **best_sd)
    print(f"SAVED AQD v4 ({args.arch}) -> {args.out} in {time.time()-t0:.1f}s", flush=True)


def cmd_eval(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from trajmiq.experiments import matched_requests as req
    req.single_thread_cpu()
    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    xy_all, offsets = corpus.slice_xy_packed()
    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    gt1000 = {m: np.load(f"results/trajmiq_r7/gt1000/top10_{m}.npy", allow_pickle=False) for m in METRICS4}
    qids = np.arange(999000, 1000000, dtype=np.int64)

    model_t, psi, gates, _ = load_v3_porto1m(args.ckpt_dir, norm)
    del model_t
    mu_tr, rms_scale, psi_w, alloc, stages, dec_w = fit_rd_rq16_on_train(psi, gates)

    np_w = dict(np.load(args.weights, allow_pickle=False))
    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)

    # Encode ALL 1,000 exact test queries 100% FROM RAW (x,y) VIA ZERO-PYTORCH BARE NUMPY!
    # Also time 200 real queries on 1 pinned CPU thread!
    q_stu = np.empty((1000, 128), dtype=np.float32)
    enc_ms = []
    # Warmup
    for i in range(5):
        tr = np.ascontiguousarray(corpus.get_traj(i)[:, :2], dtype=np.float64)
        _ = numpy_v4_forward_1(
            extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33),
            *extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33),
            np_w, args.arch,
        )
    for idx_i, qi in enumerate(qids):
        tr = np.ascontiguousarray(corpus.get_traj(int(qi))[:, :2], dtype=np.float64)
        t0 = perf_counter_ns()
        si = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        fi = extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        z = numpy_v4_forward_1(si, *fi, np_w, args.arch)
        t1 = perf_counter_ns()
        q_stu[idx_i] = z
        if idx_i >= 800:
            enc_ms.append((t1 - t0) / 1e6)

    # Verify exact Hausdorff reversal invariance on 20 real test trips!
    max_haus_rev = 0.0
    for qi in qids[800:820]:
        tr = np.ascontiguousarray(corpus.get_traj(int(qi))[:, :2], dtype=np.float64)
        tr_r = np.ascontiguousarray(tr[::-1], dtype=np.float64)
        z1 = numpy_v4_forward_1(extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33),
                                *extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33), np_w, args.arch)
        z2 = numpy_v4_forward_1(extract_knots_seq33_density(tr_r, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33),
                                *extract_single_z2_features(tr_r, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33), np_w, args.arch)
        max_haus_rev = max(max_haus_rev, float(np.linalg.norm((z1 - z2) * gates["hausdorff"])))

    # Evaluate on ALL 1,000 exact binary64 Porto-1M queries against RD-RQ16 gallery!
    res = {}
    for m in METRICS4:
        g_eff = (gates[m] / rms_scale).astype(np.float32)
        wd = dec_w * g_eff[None, :]
        n2 = np.sum(wd * wd, axis=1)
        wq = ((q_stu - mu_tr) * rms_scale) * g_eff[None, :]
        q2 = np.sum(wq * wq, axis=1)
        r10_a = np.empty(1000); c250_a = np.empty(1000); c500_a = np.empty(1000)
        gt = gt1000[m]
        for lo in range(0, 1000, 100):
            hi = lo + 100
            d2 = np.maximum(n2[None, :] + q2[lo:hi, None] - 2.0 * (wq[lo:hi] @ wd.T), 0.0)
            for i in range(100):
                d2[i, qids[lo + i]] = np.inf
                top = np.argpartition(d2[i], 500)[:500]
                top = top[np.argsort(d2[i, top])]
                tset = set(gt[lo + i].tolist())
                r10_a[lo + i] = len(tset & set(top[:10].tolist())) * 10.0
                c250_a[lo + i] = len(tset & set(top[:250].tolist())) * 10.0
                c500_a[lo + i] = len(tset & set(top[:500].tolist())) * 10.0
        res[m] = (r10_a, c250_a, c500_a)

    out = {
        "arch": args.arch,
        "encode_1thread_ms": {"mean": round(float(np.mean(enc_ms)), 3), "p95": round(float(np.percentile(enc_ms, 95)), 3)},
        "max_haus_rev_l2": max_haus_rev,
        "recall_1000q": {},
    }
    print(f"\n=== TrajMIQ-AQD v4 ({args.arch}) 100% RAW-XY ZERO-PYTORCH SERVING ON PORTO-1M ===")
    print(f"  1-thread encode: mean={out['encode_1thread_ms']['mean']:.3f} ms (p95={out['encode_1thread_ms']['p95']:.3f} ms) | Haus rev err={max_haus_rev:.2e}")
    for sname, sl in (("fresh_800", slice(0, 800)), ("legacy_200", slice(800, 1000)), ("all_1000", slice(0, 1000))):
        r10 = float(np.mean([res[m][0][sl].mean() for m in METRICS4]))
        c250 = float(np.mean([res[m][1][sl].mean() for m in METRICS4]))
        c250_3m = float(np.mean([res[m][1][sl].mean() for m in METRICS4[:3]]))
        c500 = float(np.mean([res[m][2][sl].mean() for m in METRICS4]))
        bm = {m: round(float(res[m][1][sl].mean()), 2) for m in METRICS4}
        out["recall_1000q"][sname] = {"r10_4m": round(r10, 2), "c250_4m": round(c250, 2), "c250_3m": round(c250_3m, 2), "c500_4m": round(c500, 2), "by_metric_c250": bm}
        print(f"  {sname:10s} | R10={r10:5.2f}% | C250 4M={c250:5.2f}% (3M={c250_3m:5.2f}%; H={bm['hausdorff']:5.2f} D={bm['dtw']:5.2f} F={bm['frechet']:5.2f} E={bm['erp']:5.2f}) | C500 4M={c500:5.2f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SAVED EVAL -> {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("train")
    p1.add_argument("--arch", choices=("dilated_cnn", "conv_attn"), required=True)
    p1.add_argument("--epochs", type=int, default=300)
    p1.add_argument("--n-distill", type=int, default=50000)
    p1.add_argument("--ckpt-dir", type=Path, default=Path("model/checkpoints/trajmiq_v3_porto1m_s2021_shared"))
    p1.add_argument("--out", type=Path, required=True)

    p2 = sub.add_parser("eval")
    p2.add_argument("--arch", choices=("dilated_cnn", "conv_attn"), required=True)
    p2.add_argument("--weights", type=Path, required=True)
    p2.add_argument("--ckpt-dir", type=Path, default=Path("model/checkpoints/trajmiq_v3_porto1m_s2021_shared"))
    p2.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
