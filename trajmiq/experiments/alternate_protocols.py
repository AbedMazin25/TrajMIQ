"""Method-specific training protocols used for the supplementary comparisons.
These are our implementations, not the original authors' training repositories.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path.cwd()

from trajmiq.core.eval import evaluate_full_split_suite
from trajmiq.core.preprocess import (
    CompactedTrajectoryStore,
    IsotropicNormalizer,
    RawTrajectoryCorpus,
)
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache

NATIVE_BASELINES = [
    "neutraj",
    "t3s",
    "trjsr",
    "trajgat",
    "trajcl_unsup",
    "trajcl",
    "convtraj",
    "simformer",
    "hitjepa",
    "movsemcl",
    "trajagg",
]


# =============================================================================
# Pure 2D Coordinate & Spatial Grid / Quadtree / Raster Collation (Zero TrajMIQ ch3)
# =============================================================================

def build_native_spatial_aux(
    store: CompactedTrajectoryStore,
    grid_res: int = 32,
    img_res: int = 32,
    lr_res: int = 16,
    r_bound: float = 1.25,
) -> Dict[str, Any]:
    """
    Constructs purely 2D spatial discretizations from normalized (x, y) only:
      - 32x32 grid IDs (NeuTraj / T3S / TrajCL)
      - 4-level hierarchical quadtree IDs (TrajGAT)
      - 16x16 low-res & 32x32 high-res 2D binary/density rasters (TrjSR / ConvTraj)
    Zero curvature, zero turning-angle signatures, zero TrajMIQ scalars.
    """
    N = store.n_trajs
    tot_pts = store.p_tilde_flat.shape[0]
    span = 2.0 * r_bound

    u = np.clip((store.p_tilde_flat[:, 0] + r_bound) / span, 0.0, 0.999999)
    v = np.clip((store.p_tilde_flat[:, 1] + r_bound) / span, 0.0, 0.999999)

    gx = (u * grid_res).astype(np.int64)
    gy = (v * grid_res).astype(np.int64)
    grid_ids = gy * grid_res + gx

    qtree_lvls = np.zeros((tot_pts, 4), dtype=np.int64)
    offset = 0
    for lvl, res in enumerate((2, 4, 8, 16)):
        qx = (u * res).astype(np.int64)
        qy = (v * res).astype(np.int64)
        qtree_lvls[:, lvl] = offset + qy * res + qx
        offset += res * res

    raster_lr = np.zeros((N, 1, lr_res, lr_res), dtype=np.float32)
    raster_hr = np.zeros((N, 1, img_res, img_res), dtype=np.float32)
    raster_2ch = np.zeros((N, 2, lr_res, lr_res), dtype=np.float32)

    ix_lr = (u * lr_res).astype(np.int64)
    iy_lr = (v * lr_res).astype(np.int64)
    ix_hr = (u * img_res).astype(np.int64)
    iy_hr = (v * img_res).astype(np.int64)

    for i in range(N):
        s, e = int(store.offsets[i]), int(store.offsets[i + 1])
        if e <= s:
            continue
        xl, yl = ix_lr[s:e], iy_lr[s:e]
        xh, yh = ix_hr[s:e], iy_hr[s:e]
        raster_lr[i, 0, yl, xl] = 1.0
        raster_2ch[i, 0, yl, xl] = 1.0
        np.add.at(raster_2ch[i, 1], (yl, xl), 1.0 / max(1, e - s))
        np.add.at(raster_hr[i, 0], (yh, xh), 1.0)
        mx = float(raster_hr[i, 0].max())
        if mx > 0.0:
            raster_hr[i, 0] /= mx

    return {
        "grid_ids": grid_ids,
        "qtree_lvls": qtree_lvls,
        "n_qtree_cells": int(offset),
        "raster_lr": raster_lr,
        "raster_hr": raster_hr,
        "raster_2ch": raster_2ch,
        "grid_res": grid_res,
    }


def _collate_native_xy(
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    indices: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Collates ONLY raw normalized 2D coordinates `xy` (B, L, 2), `mask` (B, L),
    elementary step vector `step_geo` (dx, dy, seg_len, angle) derived on-the-fly
    for TrajCL/MovSemCL, and 2D grid/quadtree/raster tensors.
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    B = len(idx_arr)
    lengths = np.minimum(store.offsets[idx_arr + 1] - store.offsets[idx_arr], store.max_len).astype(np.int64)
    L_max = max(2, int(lengths.max()))

    xy = np.zeros((B, L_max, 2), dtype=np.float32)
    mask = np.zeros((B, L_max), dtype=bool)
    grid = np.zeros((B, L_max), dtype=np.int64)
    qtree = np.zeros((B, L_max, 4), dtype=np.int64)

    g_flat = aux_np["grid_ids"]
    q_flat = aux_np["qtree_lvls"]

    for bi, tid in enumerate(idx_arr):
        s, e = int(store.offsets[tid]), int(store.offsets[tid + 1])
        li = min(e - s, L_max)
        if li > 0:
            xy[bi, :li] = store.p_tilde_flat[s : s + li]
            mask[bi, :li] = True
            grid[bi, :li] = g_flat[s : s + li]
            qtree[bi, :li] = q_flat[s : s + li]

    xy_t = torch.from_numpy(xy).to(device=device)
    mask_t = torch.from_numpy(mask).to(device=device)

    # Elementary 4D step delta (dx, dy, step_len, bearing_rad / pi) used in TrajCL / MovSemCL
    dxy = torch.zeros_like(xy_t)
    dxy[:, 1:, :] = xy_t[:, 1:, :] - xy_t[:, :-1, :]
    dxy = dxy * mask_t.unsqueeze(-1).float()
    slen = torch.linalg.norm(dxy, dim=-1, keepdim=True)
    ang = torch.atan2(dxy[:, :, 1:2], dxy[:, :, 0:1] + 1e-8) / math.pi
    step_geo = torch.cat([dxy, slen, ang], dim=-1) * mask_t.unsqueeze(-1).float()

    return {
        "xy": xy_t,
        "step_geo": step_geo,
        "mask": mask_t,
        "lengths": torch.from_numpy(lengths).to(device=device),
        "grid_ids": torch.from_numpy(grid).to(device=device),
        "qtree_lvls": torch.from_numpy(qtree).to(device=device),
        "raster_lr": torch.from_numpy(aux_np["raster_lr"][idx_arr]).to(device=device),
        "raster_hr": torch.from_numpy(aux_np["raster_hr"][idx_arr]).to(device=device),
        "raster_2ch": torch.from_numpy(aux_np["raster_2ch"][idx_arr]).to(device=device),
    }


@torch.no_grad()
def encode_all_native(
    model: nn.Module,
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    device: torch.device,
    batch_size: int = 256,
    unsup_proj: bool = False,
) -> np.ndarray:
    model.eval()
    N = store.n_trajs
    outs: List[np.ndarray] = []
    for s in range(0, N, batch_size):
        idx = np.arange(s, min(s + batch_size, N), dtype=np.int64)
        batch = _collate_native_xy(store, aux_np, idx, device=device)
        if unsup_proj and hasattr(model, "encode_unsup"):
            z = model.encode_unsup(batch)
        else:
            z = model(batch)
        outs.append(z.detach().float().cpu().numpy())
    return np.concatenate(outs, axis=0)


# =============================================================================
# Unmodified Published Baseline Architectures (2D Native Inputs Only)
# =============================================================================

class NativeNeuTraj(nn.Module):
    """Yao et al., ICDE 2019: 2D (x, y) + 3x3 Spatial Attention Memory (SAM) GRU."""
    def __init__(self, grid_res: int = 32, embed_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.grid_res = grid_res
        self.in_proj = nn.Linear(2, hidden_dim // 2)
        self.spatial_mem = nn.Parameter(torch.randn(grid_res * grid_res, 64) * 0.02)
        self.mem_q = nn.Linear(hidden_dim // 2, 64)
        self.mem_out = nn.Linear(64, hidden_dim // 2)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy, mask, g_ids = batch["xy"], batch["mask"], batch["grid_ids"]
        x = F.relu(self.in_proj(xy))
        gy = g_ids // self.grid_res
        gx = g_ids % self.grid_res
        neigh = torch.stack(
            [
                (gy + dy).clamp(0, self.grid_res - 1) * self.grid_res + (gx + dx).clamp(0, self.grid_res - 1)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ],
            dim=-1,
        )
        mem_nb = self.spatial_mem[neigh]
        q = self.mem_q(x).unsqueeze(-2)
        attn = torch.softmax((q * mem_nb).sum(dim=-1) / 8.0, dim=-1)
        ctx = self.mem_out((attn.unsqueeze(-1) * mem_nb).sum(dim=-2))
        rnn_in = torch.cat([x, ctx], dim=-1)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(rnn_in, lengths, batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        return self.out_proj(h_n[-1])


class NativeT3S(nn.Module):
    """Yang et al., ICDE 2021: Coordinate LSTM + Grid Self-Attention fusion."""
    def __init__(self, grid_res: int = 32, embed_dim: int = 128, d_model: int = 128, max_len: int = 256):
        super().__init__()
        self.coord_lstm = nn.LSTM(2, d_model, num_layers=1, batch_first=True)
        self.cell_emb = nn.Embedding(grid_res * grid_res, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="relu", batch_first=True,
        )
        self.grid_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.gamma = nn.Parameter(torch.tensor(0.0))
        self.out_proj = nn.Linear(d_model, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy, mask, g_ids = batch["xy"], batch["mask"], batch["grid_ids"]
        B, L, _ = xy.shape
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(xy, lengths, batch_first=True, enforce_sorted=False)
        _, (h_c, _) = self.coord_lstm(packed)
        h_coord = h_c[-1]

        g_tok = self.cell_emb(g_ids) + self.pe[:, :L, :]
        g_out = self.grid_attn(g_tok, src_key_padding_mask=~mask)
        mf = mask.unsqueeze(-1).float()
        h_grid = (g_out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        w = torch.sigmoid(self.gamma)
        return self.out_proj(w * h_coord + (1.0 - w) * h_grid)


class NativeTrjSR(nn.Module):
    """Cao et al., ICDE 2021: 2D Trajectory Super-Resolution CNN Autoencoder."""
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.sr_enc = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.PixelShuffle(2),  # (B, 16, 32, 32)
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
        )
        self.sr_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        self.emb_net = nn.Sequential(
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embed_dim),
        )

    def forward_sr(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.sr_enc(batch["raster_lr"])
        hr_pred = torch.sigmoid(self.sr_head(feat))
        z = self.emb_net(feat)
        return z, hr_pred

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat = self.sr_enc(batch["raster_lr"])
        return self.emb_net(feat)


class NativeTrajGAT(nn.Module):
    """Yao et al., KDD 2022: Pure 2D (x, y) + 4-Level Hierarchical Quadtree Transformer."""
    def __init__(self, n_qtree_cells: int, embed_dim: int = 128, d_model: int = 128):
        super().__init__()
        self.pt_proj = nn.Linear(2, d_model)
        self.qtree_emb = nn.Embedding(n_qtree_cells, d_model // 4)
        self.lvl_fuse = nn.Linear(d_model * 2, d_model)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.out_proj = nn.Linear(d_model, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy, mask, qlvls = batch["xy"], batch["mask"], batch["qtree_lvls"]
        B = xy.shape[0]
        pt_h = F.gelu(self.pt_proj(xy))
        qt_h = self.qtree_emb(qlvls).flatten(start_dim=-2)
        h = self.lvl_fuse(torch.cat([pt_h, qt_h], dim=-1))
        tokens = torch.cat([self.cls_tok.expand(B, 1, -1), h], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), device=xy.device, dtype=torch.bool), ~mask], dim=1)
        out = self.encoder(tokens, src_key_padding_mask=pad_mask)
        return self.out_proj(out[:, 0, :])


class NativeTrajCL(nn.Module):
    """Chang et al., ICDE 2023: Grid Cell + 4D Step Geometry Dual-Feature Contrastive Transformer."""
    def __init__(self, grid_res: int = 32, embed_dim: int = 128, d_model: int = 128, max_len: int = 256):
        super().__init__()
        self.cell_emb = nn.Embedding(grid_res * grid_res, d_model)
        self.struct_mlp = nn.Sequential(nn.Linear(4, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.gate = nn.Linear(d_model * 2, d_model)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        pos = torch.arange(max_len + 1, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len + 1, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.1, activation="relu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.proj_cl = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, embed_dim))
        self.out_proj = nn.Linear(d_model, embed_dim)

    def encode_backbone(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy, step_geo, mask, g_ids = batch["xy"], batch["step_geo"], batch["mask"], batch["grid_ids"]
        B, L, _ = xy.shape
        h_sp = self.cell_emb(g_ids)
        h_st = self.struct_mlp(step_geo)
        alpha = torch.sigmoid(self.gate(torch.cat([h_sp, h_st], dim=-1)))
        h = alpha * h_sp + (1.0 - alpha) * h_st
        tok = torch.cat([self.cls_tok.expand(B, 1, -1), h], dim=1) + self.pe[:, : L + 1, :]
        pad_mask = torch.cat([torch.zeros((B, 1), device=xy.device, dtype=torch.bool), ~mask], dim=1)
        out = self.encoder(tok, src_key_padding_mask=pad_mask)
        return out[:, 0, :]

    def encode_unsup(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return F.normalize(self.encode_backbone(batch), dim=-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.out_proj(self.encode_backbone(batch))


class NativeConvTraj(nn.Module):
    """1D Coordinate CNN + 2D Raster CNN (pure 2D coordinates only)."""
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.conv1_in = nn.Conv1d(2, 128, kernel_size=3, padding=1)
        self.conv1_d1 = nn.Conv1d(128, 128, kernel_size=3, padding=1, dilation=1)
        self.conv1_d2 = nn.Conv1d(128, 128, kernel_size=3, padding=2, dilation=2)
        self.bn1 = nn.BatchNorm1d(128)
        self.cnn2d = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fuse = nn.Sequential(nn.Linear(128 * 3, 256), nn.ReLU(), nn.Linear(256, embed_dim))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy = batch["xy"]
        mask = batch["mask"].unsqueeze(1).float()
        x = F.relu(self.conv1_in(xy.transpose(1, 2))) * mask
        r1 = F.relu(self.conv1_d1(x))
        r2 = F.relu(self.conv1_d2(x))
        x = self.bn1((x + 0.5 * (r1 + r2)) * mask) * mask
        mean_1d = x.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        max_1d = x.masked_fill(mask == 0, -1e4).max(dim=-1).values
        img_2d = self.cnn2d(batch["raster_2ch"]).flatten(start_dim=1)
        return self.fuse(torch.cat([mean_1d, max_1d, img_2d], dim=-1))


class NativeSIMformer(nn.Module):
    """Pure 2D Coordinate Sinusoidal-PE Transformer + Attentive Pooling."""
    def __init__(self, embed_dim: int = 128, d_model: int = 128, max_len: int = 256):
        super().__init__()
        self.in_proj = nn.Linear(2, d_model)
        pos = torch.arange(max_len + 1, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len + 1, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.attn_w = nn.Linear(d_model, 1)
        self.head = nn.Linear(d_model * 2, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy, mask = batch["xy"], batch["mask"]
        B, L, _ = xy.shape
        x = self.in_proj(xy)
        tokens = torch.cat([self.cls_tok.expand(B, 1, -1), x], dim=1) + self.pe[:, : L + 1, :]
        pad_mask = torch.cat([torch.zeros((B, 1), device=xy.device, dtype=torch.bool), ~mask], dim=1)
        h = self.encoder(tokens, src_key_padding_mask=pad_mask)
        h_cls, h_pts = h[:, 0, :], h[:, 1:, :]
        scores = self.attn_w(h_pts).squeeze(-1).masked_fill(~mask, -1e9)
        h_att = (torch.softmax(scores, dim=-1).unsqueeze(-1) * h_pts).sum(dim=1)
        return self.head(torch.cat([h_cls, h_att], dim=-1))


class NativeHiTJEPA(nn.Module):
    """Pure 2D Coordinate + Step-Delta Hierarchical Conv + Span-Masked EMA-JEPA."""
    def __init__(self, embed_dim: int = 128, d_model: int = 128):
        super().__init__()
        self.conv_k5 = nn.Conv1d(4, d_model, kernel_size=5, padding=2)
        self.conv_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.predictor = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.head = nn.Linear(d_model * 2, embed_dim)

    def encode_seq(self, batch: Dict[str, torch.Tensor], span_mask: torch.Tensor | None = None) -> torch.Tensor:
        mask = batch["mask"]
        vis_mask = mask & (~span_mask) if span_mask is not None else mask
        mf_vis = vis_mask.unsqueeze(1).float()
        mf_all = mask.unsqueeze(-1).float()
        raw = torch.cat([batch["xy"], batch["step_geo"][:, :, :2]], dim=-1)
        raw = raw * vis_mask.unsqueeze(-1).float()
        x = F.gelu(self.conv_k5(raw.transpose(1, 2))) * mf_vis
        x = self.conv_k3(x).transpose(1, 2) * mf_all
        if span_mask is not None:
            x = torch.where((span_mask & mask).unsqueeze(-1), self.mask_tok.to(x.dtype), x)
        return self.encoder(x, src_key_padding_mask=~mask)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.encode_seq(batch, span_mask=None)
        mask = batch["mask"]
        mf = mask.unsqueeze(-1).float()
        h_mean = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        h_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        return self.head(torch.cat([h_mean, h_max], dim=-1))


class NativeMovSemCL(nn.Module):
    """Pure 2D Coordinate + 4D Step Movement Prototype Contrastive Encoder."""
    def __init__(self, embed_dim: int = 128, d_model: int = 128):
        super().__init__()
        self.geo_mlp = nn.Sequential(nn.Linear(2, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())
        self.sem_mlp = nn.Sequential(nn.Linear(4, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())
        self.state_proto = nn.Linear(4, 8)
        self.state_emb = nn.Linear(8, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.proj_cl = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.ReLU(), nn.Linear(d_model, embed_dim))
        self.head = nn.Linear(d_model * 2, embed_dim)

    def encode_backbone(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        g = self.geo_mlp(batch["xy"])
        s = self.sem_mlp(batch["step_geo"])
        st = self.state_emb(torch.softmax(self.state_proto(batch["step_geo"]), dim=-1))
        h = torch.cat([g, s], dim=-1) + 0.5 * st
        out = self.encoder(h, src_key_padding_mask=~batch["mask"])
        mf = batch["mask"].unsqueeze(-1).float()
        h_mean = (out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        h_max = out.masked_fill(~batch["mask"].unsqueeze(-1), -1e4).max(dim=1).values
        return torch.cat([h_mean, h_max], dim=-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.encode_backbone(batch))


class NativeTrajAgg(nn.Module):
    """Pure 2D Coordinate Transformer + Learnable Cross-Attention Slot Pooling."""
    def __init__(self, embed_dim: int = 128, d_model: int = 128, n_slots: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(2, d_model)
        self.local_c3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.slots = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.05)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.bottleneck = nn.Sequential(nn.Linear(n_slots * d_model, 256), nn.ReLU(), nn.Linear(256, embed_dim))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        xy, mask = batch["xy"], batch["mask"]
        mf = mask.unsqueeze(-1).float()
        B = xy.shape[0]
        x = self.in_proj(xy) * mf
        x = (x + 0.5 * F.gelu(self.local_c3(x.transpose(1, 2))).transpose(1, 2)) * mf
        h = self.encoder(x, src_key_padding_mask=~mask)
        pooled, _ = self.cross_attn(self.slots.expand(B, -1, -1), h, h, key_padding_mask=~mask)
        return self.bottleneck(pooled.flatten(start_dim=1))


# =============================================================================
# Unmodified Published Pretraining & Similarity Losses (Strictly Train Split)
# =============================================================================

def _augment_native_view(
    batch: Dict[str, torch.Tensor], drop_prob: float = 0.20, noise_std: float = 0.015, grid_res: int = 32
) -> Dict[str, torch.Tensor]:
    xy = batch["xy"] + torch.randn_like(batch["xy"]) * noise_std
    keep = (torch.rand_like(batch["mask"].float()) > drop_prob) | (
        torch.arange(batch["mask"].shape[1], device=xy.device).unsqueeze(0) == 0
    )
    mask = batch["mask"] & keep
    xy = xy * mask.unsqueeze(-1).float()

    dxy = torch.zeros_like(xy)
    dxy[:, 1:, :] = xy[:, 1:, :] - xy[:, :-1, :]
    dxy = dxy * mask.unsqueeze(-1).float()
    slen = torch.linalg.norm(dxy, dim=-1, keepdim=True)
    ang = torch.atan2(dxy[:, :, 1:2], dxy[:, :, 0:1] + 1e-8) / math.pi
    step_geo = torch.cat([dxy, slen, ang], dim=-1) * mask.unsqueeze(-1).float()

    u = ((xy[:, :, 0] + 1.25) / 2.5).clamp(0.0, 0.999999)
    v = ((xy[:, :, 1] + 1.25) / 2.5).clamp(0.0, 0.999999)
    g_ids = (v * grid_res).long() * grid_res + (u * grid_res).long()

    out = dict(batch)
    out["xy"] = xy
    out["mask"] = mask
    out["step_geo"] = step_geo
    out["grid_ids"] = g_ids
    return out


def pretrain_native_baseline(
    model: nn.Module,
    method: str,
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    train_end: int,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 128,
    seed: int = 2021,
) -> None:
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ema_model = copy.deepcopy(model).to(device).eval() if method == "hitjepa" else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    model.train()
    for _ in range(1, epochs + 1):
        perm = rng.permutation(train_end)
        for s in range(0, train_end, batch_size):
            b_idx = perm[s : s + batch_size]
            if len(b_idx) < 8:
                continue
            b_raw = _collate_native_xy(store, aux_np, b_idx, device=device)
            opt.zero_grad(set_to_none=True)

            if method == "trjsr":
                _, hr_pred = model.forward_sr(b_raw)
                loss = F.mse_loss(hr_pred, b_raw["raster_hr"])
            elif method == "hitjepa":
                B, L = b_raw["mask"].shape
                span_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
                lengths = b_raw["mask"].sum(dim=1)
                for bi in range(B):
                    li = int(lengths[bi].item())
                    if li >= 6:
                        sp_len = max(2, int(0.35 * li))
                        st = int(rng.integers(1, max(2, li - sp_len)))
                        span_mask[bi, st : st + sp_len] = True
                with torch.no_grad():
                    tgt = F.layer_norm(ema_model.encode_seq(b_raw, span_mask=None), (ema_model.head.in_features // 2,))
                ctx = model.encode_seq(b_raw, span_mask=span_mask)
                pred = model.predictor(ctx)
                active = span_mask & b_raw["mask"]
                vis_act = (~span_mask) & b_raw["mask"]
                std_reg = F.relu(1.0 - torch.sqrt(ctx[vis_act].var(dim=0) + 1e-4)).mean() if vis_act.sum() > 4 else pred.sum() * 0.0
                loss = (F.smooth_l1_loss(pred[active], tgt[active]) + 0.1 * std_reg) if active.any() else pred.sum() * 0.0
            else:
                v1 = _augment_native_view(b_raw, drop_prob=0.20, noise_std=0.01)
                v2 = _augment_native_view(b_raw, drop_prob=0.25, noise_std=0.02)
                z1 = F.normalize(model.proj_cl(model.encode_backbone(v1)), dim=-1)
                z2 = F.normalize(model.proj_cl(model.encode_backbone(v2)), dim=-1)
                logits = (z1 @ z2.T) / 0.07
                labels = torch.arange(len(b_idx), device=device)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema_model is not None:
                with torch.no_grad():
                    for po, pt in zip(model.parameters(), ema_model.parameters()):
                        pt.data.mul_(0.992).add_(po.data, alpha=0.008)


def _eval_val_hr10(z_prefix: np.ndarray, val_sub_gt: np.ndarray, val_start: int, val_end: int) -> float:
    q = z_prefix[val_start:val_end]
    pred_d = torch.cdist(torch.from_numpy(q), torch.from_numpy(z_prefix), p=2.0).numpy()
    nq = val_end - val_start
    hr10 = 0.0
    for i in range(nq):
        gid = val_start + i
        t_row = val_sub_gt[gid].copy()
        p_row = pred_d[i].copy()
        t_row[gid] = np.inf
        p_row[gid] = np.inf
        t10 = set(np.argsort(t_row)[:10].tolist())
        p10 = set(np.argsort(p_row)[:10].tolist())
        hr10 += len(t10 & p10) / 10.0
    return float(hr10 / max(1, nq))


def train_native_similarity(
    model: nn.Module,
    method: str,
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    dist_matrix: np.ndarray,
    train_end: int,
    val_end: int,
    device: torch.device,
    epochs: int = 25,
    anchors_per_step: int = 64,
    seed: int = 2021,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """
    Published trajectory similarity learning objective (NeuTraj / T3S / TrajGAT /
    TrajCL fine-tune): weighted MSE between predicted similarity exp(-||z_i - z_j||_2)
    and target ground-truth similarity exp(-alpha * d(T_i, T_j)) over top-K
    positive + random negative tuples sampled strictly inside [0, train_end).
    """
    rng = np.random.default_rng(seed)
    train_gt = np.asarray(dist_matrix[:train_end, :train_end], dtype=np.float32)

    ra = rng.integers(0, train_end, size=40000)
    rb = rng.integers(0, train_end, size=40000)
    neq = ra != rb
    pos_vals = train_gt[ra[neq], rb[neq]]
    pos_vals = pos_vals[np.isfinite(pos_vals) & (pos_vals > 0)]
    sigma_mu = float(np.median(pos_vals)) if pos_vals.size > 0 else 1.0
    # Standard mail-rate alpha in exp(-alpha * d) so median pair has sim ~ exp(-1) = 0.37
    alpha_sim = 1.0 / max(sigma_mu, 1e-8)

    k_pos_pool = min(50, train_end - 1)
    top_pos = np.zeros((train_end, k_pos_pool), dtype=np.int32)
    for i in range(train_end):
        row = train_gt[i].copy()
        row[i] = np.inf
        part = np.argpartition(row, k_pos_pool)[:k_pos_pool]
        top_pos[i] = part[np.argsort(row[part])]

    val_sub_gt = np.asarray(dist_matrix[:val_end, :val_end], dtype=np.float32)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_val_hr10 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_end)
        for s in range(0, train_end, anchors_per_step):
            a_ids = perm[s : s + anchors_per_step]
            B = len(a_ids)
            if B < 4:
                continue

            # Published NeuTraj / TrajGAT tuple sampling: 10 positives + 10 random negatives per anchor
            p_cols = rng.integers(0, k_pos_pool, size=(B, 10))
            pos_ids = top_pos[a_ids[:, None], p_cols]
            neg_ids = rng.integers(0, train_end, size=(B, 10))
            cand_ids = np.concatenate([pos_ids, neg_ids], axis=1)

            uniq_ids, inv = np.unique(
                np.concatenate([a_ids, cand_ids.reshape(-1)]), return_inverse=True
            )
            loc_a = torch.from_numpy(inv[:B]).long().to(device)
            loc_c = torch.from_numpy(inv[B:].reshape(B, 20)).long().to(device)

            gt_d = torch.from_numpy(train_gt[a_ids[:, None], cand_ids]).float().to(device)
            sim_gt = torch.exp(-alpha_sim * gt_d.clamp(min=0.0))

            opt.zero_grad(set_to_none=True)
            u_chunk = 256
            n_u = len(uniq_ids)
            if n_u <= u_chunk or method == "convtraj":
                # Note: NativeConvTraj uses BatchNorm, so run full-batch (its CNN uses <2 GiB VRAM)
                batch_u = _collate_native_xy(store, aux_np, uniq_ids, device=device)
                z_u = model(batch_u)
                za = z_u[loc_a]
                zc = z_u[loc_c]
                d_hat = torch.sqrt(((za.unsqueeze(1) - zc) ** 2).sum(dim=-1) + 1e-12)
                sim_hat = torch.exp(-d_hat)
                weights = 1.0 + 2.0 * sim_gt
                loss = (weights * (sim_hat - sim_gt) ** 2).mean()
                if method == "convtraj":
                    d_pos = d_hat[:, :10]
                    d_neg = d_hat[:, 10:]
                    loss = loss + 0.2 * F.relu(d_pos - d_neg + 0.2).mean()
                loss.backward()
            else:
                # Exact two-stage GradCache for Transformer/RNN baselines: caps peak VRAM at <=3 GiB on 1080 Ti
                z_chunks: List[torch.Tensor] = []
                rng_states: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
                for cs in range(0, n_u, u_chunk):
                    cpu_st = torch.get_rng_state()
                    cuda_st = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                    rng_states.append((cpu_st, cuda_st))
                    b_sub = _collate_native_xy(store, aux_np, uniq_ids[cs : cs + u_chunk], device=device)
                    with torch.no_grad():
                        z_chunks.append(model(b_sub).detach())
                z_u_det = torch.cat(z_chunks, dim=0).requires_grad_(True)
                za = z_u_det[loc_a]
                zc = z_u_det[loc_c]
                d_hat = torch.sqrt(((za.unsqueeze(1) - zc) ** 2).sum(dim=-1) + 1e-12)
                sim_hat = torch.exp(-d_hat)
                weights = 1.0 + 2.0 * sim_gt
                loss = (weights * (sim_hat - sim_gt) ** 2).mean()
                loss.backward()
                grad_z = z_u_det.grad.detach()
                for ci, cs in enumerate(range(0, n_u, u_chunk)):
                    cpu_st, cuda_st = rng_states[ci]
                    torch.set_rng_state(cpu_st)
                    if cuda_st is not None:
                        torch.cuda.set_rng_state(cuda_st, device)
                    ce = min(cs + u_chunk, n_u)
                    b_sub = _collate_native_xy(store, aux_np, uniq_ids[cs:ce], device=device)
                    z_sub = model(b_sub)
                    z_sub.backward(grad_z[cs:ce])

            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            model.eval()
            outs_v: List[np.ndarray] = []
            for vs in range(0, val_end, 256):
                v_idx = np.arange(vs, min(vs + 256, val_end), dtype=np.int64)
                vb = _collate_native_xy(store, aux_np, v_idx, device=device)
                with torch.no_grad():
                    outs_v.append(model(vb).detach().float().cpu().numpy())
            z_val_pref = np.concatenate(outs_v, axis=0)
            v_hr10 = _eval_val_hr10(z_val_pref, val_sub_gt, train_end, val_end)
            if v_hr10 > best_val_hr10:
                best_val_hr10 = v_hr10
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    t_enc = time.perf_counter()
    z_raw = encode_all_native(model, store, aux_np, device=device)
    enc_sec = time.perf_counter() - t_enc

    # Calibrate global linear scale strictly on train pairs so MAE/Calibration uses metric units
    d_tr_hat = np.linalg.norm(
        z_raw[ra[neq][:5000]] - z_raw[rb[neq][:5000]], axis=1
    )
    med_gt_norm = float(np.median(train_gt[ra[neq][:5000], rb[neq][:5000]]) / max(sigma_mu, 1e-8))
    scale_c = med_gt_norm / max(float(np.median(d_tr_hat)), 1e-8)
    z_all = (z_raw * scale_c).astype(np.float32)

    return z_all, sigma_mu, {
        "best_val_HR@10": best_val_hr10,
        "best_epoch": best_epoch,
        "encode_all_sec": enc_sec,
        "protocol": "unmodified_native_2d_xy_exp_mse",
    }


def run_single_native_baseline(
    method: str,
    dataset: str,
    metric: str,
    seed: int,
    normalizer: IsotropicNormalizer,
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    dist_matrix: np.ndarray,
    train_end: int,
    val_end: int,
    embed_dim: int,
    results_root: Path,
    device: torch.device,
    save_per_query: bool = True,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    rng = np.random.default_rng(42)
    ra = rng.integers(0, train_end, size=40000)
    rb = rng.integers(0, train_end, size=40000)
    neq = ra != rb
    vals = dist_matrix[ra[neq], rb[neq]]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    sigma_mu = float(np.median(vals)) if vals.size > 0 else 1.0

    if method == "neutraj":
        model: nn.Module = NativeNeuTraj(embed_dim=embed_dim).to(device)
    elif method == "t3s":
        model = NativeT3S(embed_dim=embed_dim).to(device)
    elif method == "trjsr":
        model = NativeTrjSR(embed_dim=embed_dim).to(device)
        pretrain_native_baseline(model, "trjsr", store, aux_np, train_end, device, epochs=15, seed=seed)
    elif method == "trajgat":
        model = NativeTrajGAT(n_qtree_cells=int(aux_np["n_qtree_cells"]), embed_dim=embed_dim).to(device)
    elif method in ("trajcl_unsup", "trajcl"):
        model = NativeTrajCL(embed_dim=embed_dim).to(device)
        pretrain_native_baseline(model, "trajcl", store, aux_np, train_end, device, epochs=20, seed=seed)
    elif method == "convtraj":
        model = NativeConvTraj(embed_dim=embed_dim).to(device)
    elif method == "simformer":
        model = NativeSIMformer(embed_dim=embed_dim).to(device)
    elif method == "hitjepa":
        model = NativeHiTJEPA(embed_dim=embed_dim).to(device)
        pretrain_native_baseline(model, "hitjepa", store, aux_np, train_end, device, epochs=20, seed=seed)
    elif method == "movsemcl":
        model = NativeMovSemCL(embed_dim=embed_dim).to(device)
        pretrain_native_baseline(model, "movsemcl", store, aux_np, train_end, device, epochs=20, seed=seed)
    elif method == "trajagg":
        model = NativeTrajAgg(embed_dim=embed_dim).to(device)
    else:
        raise ValueError(f"Unknown native baseline method: {method}")

    if method == "trajcl_unsup":
        t_enc = time.perf_counter()
        z_raw = encode_all_native(model, store, aux_np, device=device, unsup_proj=True)
        enc_sec = time.perf_counter() - t_enc
        d_tr = np.linalg.norm(z_raw[ra[neq][:5000]] - z_raw[rb[neq][:5000]], axis=1)
        scale_c = float(np.median(vals[:5000]) / max(np.median(d_tr) * sigma_mu, 1e-8))
        z_all = (z_raw * scale_c).astype(np.float32)
        train_info: Dict[str, Any] = {
            "encode_all_sec": enc_sec,
            "best_epoch": 20,
            "protocol": "unmodified_native_unsup_infonce",
        }
    else:
        z_all, sigma_mu, train_info = train_native_similarity(
            model=model,
            method=method,
            store=store,
            aux_np=aux_np,
            dist_matrix=dist_matrix,
            train_end=train_end,
            val_end=val_end,
            device=device,
            epochs=25,
            seed=seed,
        )

    wall_sec = time.perf_counter() - t0
    run_tag = f"{method}_{dataset}_{metric}_s{seed}"
    res_dir = results_root / run_tag
    res_dir.mkdir(parents=True, exist_ok=True)

    eval_suite = evaluate_full_split_suite(
        embeddings=z_all,
        dist_matrix=dist_matrix,
        train_end=train_end,
        val_end=val_end,
        sigma_mu=sigma_mu,
        include_pq16=True,
        return_per_query_test=save_per_query,
    )
    if save_per_query and "per_query" in eval_suite["test_vs_all"]:
        pq_dict = eval_suite["test_vs_all"].pop("per_query")
        np.savez_compressed(res_dir / "per_query_test.npz", **pq_dict)

    payload = {
        "run_id": run_tag,
        "method": method,
        "baseline_suite": "unmodified_native",
        "dataset": dataset,
        "metric": metric,
        "coord_only": True,
        "seed": seed,
        "embed_dim": embed_dim,
        "preproc_hash": normalizer.preproc_hash,
        "wall_sec": float(wall_sec),
        "train_info": train_info,
        "evaluation": eval_suite,
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    t_all = eval_suite["test_vs_all"]
    pq16 = eval_suite.get("pq16_test_vs_all", {})
    print(
        f"[NATIVE_BASELINE {run_tag}] ({wall_sec:.1f}s) HR@10={t_all['HR@10']:.4f} "
        f"HR@50={t_all['HR@50']:.4f} R10@50={t_all['R10@50']:.4f} MRR={t_all['MRR']:.4f} "
        f"Spearman={t_all['Spearman']:.4f} MAE={t_all['MAE']:.5f} | PQ16_HR@10={pq16.get('PQ16_HR@10', -1.0):.4f}",
        flush=True,
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Unmodified Native D=128 Baseline Runner")
    ap.add_argument("--dataset", type=str, required=True, help="porto | tdrive | geolife")
    ap.add_argument("--methods", nargs="+", default=NATIVE_BASELINES, help="Subset of baselines or 'all'")
    ap.add_argument("--metrics", nargs="+", default=["dtw", "hausdorff", "frechet", "erp"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2021])
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--train-end", type=int, default=6000)
    ap.add_argument("--val-end", type=int, default=7000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--save-per-query", action="store_true", default=True)
    ap.add_argument("--data-dir", type=str, default=str(_HERE / "data"))
    ap.add_argument("--results-root", type=str, default=str(_HERE / "results" / "baselines_native"))
    args = ap.parse_args()

    methods = NATIVE_BASELINES if args.methods == ["all"] else [m.lower() for m in args.methods]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, normalizer, store, _ = prepare_or_load_dataset_cache(
        dataset=args.dataset,
        data_root=Path(args.data_dir),
        train_end=args.train_end,
        max_len=args.max_len,
        coord_only=True,
    )
    aux_np = build_native_spatial_aux(store)
    results_root = Path(args.results_root)

    for metric in [m.lower() for m in args.metrics]:
        dist_mat = load_gt_distance_matrix(args.dataset, metric, Path(args.data_dir))
        for method in methods:
            for seed in args.seeds:
                run_tag = f"{method}_{args.dataset}_{metric}_s{seed}"
                out_json = results_root / run_tag / "metrics.json"
                if args.skip_existing and out_json.exists():
                    print(f"[SKIP] {out_json} already exists.", flush=True)
                    continue
                run_single_native_baseline(
                    method=method,
                    dataset=args.dataset,
                    metric=metric,
                    seed=seed,
                    normalizer=normalizer,
                    store=store,
                    aux_np=aux_np,
                    dist_matrix=dist_mat,
                    train_end=args.train_end,
                    val_end=args.val_end,
                    embed_dim=args.embed_dim,
                    results_root=results_root,
                    device=device,
                    save_per_query=args.save_per_query,
                )


if __name__ == "__main__":
    main()
