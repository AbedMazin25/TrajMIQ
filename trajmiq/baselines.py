"""
Unified Zero-Leakage Matched D=128 Baseline Suite for PVLDB Vol. 20 (TrajMIQ v2.6).

Implements and evaluates 11 trajectory similarity baselines under the EXACT same
zero-leakage split (`train=[0, 6000)`, `val=[6000, 7000)`, `test=[7000, 10000)`),
matched information budget (`--coord-only` default vs `--full-kinematics`),
matched embedding dimension (`D = 128`, 512 bytes float32 / 16 bytes PQ16),
and unified evaluator (`trajmiq/core/eval.py`):

  1. coord_sw2       : Closed-form 2D Sliced-Wasserstein-2 (16 ortho dirs x 8 quantiles)
  2. coord_transport : Closed-form Multi-Scale Coordinate Transport + Chords (D=128)
  3. neutraj         : NeuTraj (Yao et al., ICDE 2019) — Spatial-Memory LSTM
  4. trajgat         : TrajGAT (Yao et al., KDD 2022) — PR-QuadTree Hierarchical GAT
  5. trajcl          : TrajCL (Chang et al., ICDE 2023) — Dual-Feature Contrastive + FT
  6. convtraj        : ConvTraj (Chang et al., TKDE 2024) — 1D Dilated Conv + 2D Grid CNN
  7. simformer       : SIMformer (2024) — Continuous Spatio-Temporal Attention Pooling
  8. hitjepa         : HiT-JEPA (2025) — Hierarchical Patch+Traj EMA-JEPA + FT
  9. movsemcl        : MovSemCL (ICDE 2025) — Movement-Semantic Contrastive + FT
 10. trajagg         : TrajAgg (KBS 2025) — Multi-Granularity Slot Aggregation Transformer
 11. trajswap_clean  : Clean leak-free control of Submission-1727 head (random slices +
                       open quantiles + tanh scalars + dense Linear->128 + unit-sphere L2)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path.cwd()

from trajmiq.core.constants import POINT_AUX_DIM, POINT_KIN_DIM, TRAJ_SCALAR_DIM
from trajmiq.core.eval import evaluate_full_split_suite
from trajmiq.core.preprocess import (
    CompactedTrajectoryStore,
    IsotropicNormalizer,
    RawTrajectoryCorpus,
    compute_coord_sw2_embeddings,
)
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache

ALL_BASELINES = [
    "coord_sw2",
    "coord_transport",
    "neutraj",
    "trajgat",
    "trajcl",
    "convtraj",
    "simformer",
    "hitjepa",
    "movsemcl",
    "trajagg",
    "trajswap_clean",
]

_PT_TOTAL_DIM = 2 + POINT_AUX_DIM + POINT_KIN_DIM  # 2 + 9 + 5 = 16
_PT_CH3_DIM = 2 + POINT_AUX_DIM                    # 2 + 9 = 11
_PT_KIN_DIM = 2 + POINT_KIN_DIM                    # 2 + 5 = 7


# =============================================================================
# Train-Only Spatial Helpers (Grid & Hierarchical Quadtree IDs + 2D Raster)
# =============================================================================

def build_spatial_aux_features(
    store: CompactedTrajectoryStore,
    r_clip: float = 1.25,
    grid_res: int = 32,
) -> Dict[str, Any]:
    """
    Construct purely train-calibrated spatial auxiliary representations from
    train-normalized `store.p_tilde_flat` (99% of points lie in `[-1.0, 1.0]^2`,
    so `[-1.25, 1.25]^2` covers the active urban span across all 32x32 grid cells):
      - grid_ids   : (N, max_len) int64 in [0, grid_res^2)
      - qtree_lvls : (N, max_len, 4) int64 quadtree cell indices at depths 1..4
      - raster_2d  : (N, 2, grid_res, grid_res) float32 binary occupancy + density
    """
    N = store.n_trajs
    L = store.max_len
    grid_ids = np.zeros((N, L), dtype=np.int64)
    qtree_lvls = np.zeros((N, L, 4), dtype=np.int64)
    raster = np.zeros((N, 2, grid_res, grid_res), dtype=np.float32)

    lvl_offsets = [0, 4, 20, 84]  # cumulative offsets for res in (2, 4, 8, 16) -> total 340
    total_qtree_cells = 4 + 16 + 64 + 256

    for i in range(N):
        s, e = int(store.offsets[i]), int(store.offsets[i + 1])
        li = min(L, e - s)
        if li <= 0:
            continue
        pts = store.p_tilde_flat[s : s + li]  # (li, 2)
        u = np.clip((pts + r_clip) / (2.0 * r_clip), 0.0, 0.999999)
        gx = (u[:, 0] * grid_res).astype(np.int64)
        gy = (u[:, 1] * grid_res).astype(np.int64)
        grid_ids[i, :li] = gy * grid_res + gx

        for lvl_idx, res in enumerate((2, 4, 8, 16)):
            qx = (u[:, 0] * res).astype(np.int64)
            qy = (u[:, 1] * res).astype(np.int64)
            qtree_lvls[i, :li, lvl_idx] = lvl_offsets[lvl_idx] + qy * res + qx

        raster[i, 0, gy, gx] = 1.0
        np.add.at(raster[i, 1], (gy, gx), 1.0 / float(li))

    return {
        "grid_ids": grid_ids,
        "qtree_lvls": qtree_lvls,
        "n_qtree_cells": total_qtree_cells,
        "raster_2d": raster,
    }


def _collate_store(
    store: CompactedTrajectoryStore,
    indices: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    b_np = store.collate_indices(indices.tolist())
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}


def _make_batch_aux(
    aux_np: Dict[str, Any],
    indices: np.ndarray,
    max_batch_len: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    idx = np.asarray(indices, dtype=np.int64)
    return {
        "grid_ids": torch.from_numpy(aux_np["grid_ids"][idx, :max_batch_len]).to(device, non_blocking=True),
        "qtree_lvls": torch.from_numpy(aux_np["qtree_lvls"][idx, :max_batch_len]).to(device, non_blocking=True),
        "raster_2d": torch.from_numpy(aux_np["raster_2d"][idx]).to(device, non_blocking=True),
    }


# =============================================================================
# Baseline Neural Architectures (All outputting matched D = 128)
# =============================================================================

class NeuTrajBaseline(nn.Module):
    def __init__(self, embed_dim: int = 128, grid_res: int = 32):
        super().__init__()
        self.grid_res = grid_res
        self.in_proj = nn.Sequential(
            nn.Linear(_PT_KIN_DIM, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )
        self.spatial_mem = nn.Parameter(torch.randn(grid_res * grid_res, 64) * 0.05)
        self.mem_q = nn.Linear(embed_dim, 64)
        self.mem_out = nn.Linear(64, embed_dim)
        self.gru = nn.LSTM(embed_dim * 2, embed_dim, num_layers=2, batch_first=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        p, kin, mask = batch["p_tilde"], batch["kin"], batch["mask"]
        g_ids = aux["grid_ids"]
        x = self.in_proj(torch.cat([p, kin], dim=-1))
        gy = torch.div(g_ids, self.grid_res, rounding_mode="floor")
        gx = g_ids % self.grid_res
        neigh_cells = [
            (gy + dy).clamp(0, self.grid_res - 1) * self.grid_res + (gx + dx).clamp(0, self.grid_res - 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
        neigh_idx = torch.stack(neigh_cells, dim=-1)
        mem_nb = self.spatial_mem[neigh_idx]
        q = self.mem_q(x).unsqueeze(-2)
        attn = torch.softmax((q * mem_nb).sum(dim=-1) / 8.0, dim=-1)
        ctx = self.mem_out((attn.unsqueeze(-1) * mem_nb).sum(dim=-2))
        rnn_in = torch.cat([x, ctx], dim=-1)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(rnn_in, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.gru(packed)
        return self.out_proj(h_n[-1])


class TrajGATBaseline(nn.Module):
    def __init__(self, n_qtree_cells: int, embed_dim: int = 128, d_model: int = 128):
        super().__init__()
        self.pt_proj = nn.Sequential(
            nn.Linear(_PT_CH3_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.qtree_emb = nn.Embedding(n_qtree_cells, d_model // 4)
        self.lvl_fuse = nn.Linear(d_model * 2, d_model)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.out_proj = nn.Linear(d_model, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        p, ch3, mask = batch["p_tilde"], batch["ch3"], batch["mask"]
        qlvls = aux["qtree_lvls"]
        B = p.shape[0]
        pt_h = self.pt_proj(torch.cat([p, ch3], dim=-1))
        qt_h = self.qtree_emb(qlvls).flatten(start_dim=-2)
        h = self.lvl_fuse(torch.cat([pt_h, qt_h], dim=-1))
        tokens = torch.cat([self.cls_tok.expand(B, 1, -1), h], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), device=p.device, dtype=torch.bool), ~mask], dim=1)
        out = self.encoder(tokens, src_key_padding_mask=pad_mask)
        return self.out_proj(out[:, 0, :])


class TrajCLBaseline(nn.Module):
    def __init__(self, grid_res: int = 32, embed_dim: int = 128, d_model: int = 128, max_len: int = 256):
        super().__init__()
        self.cell_emb = nn.Embedding(grid_res * grid_res, d_model)
        self.struct_mlp = nn.Sequential(nn.Linear(_PT_KIN_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.gate = nn.Linear(d_model * 2, d_model)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        pos = torch.arange(max_len + 1, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len + 1, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.proj_cl = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, embed_dim))
        self.out_proj = nn.Linear(d_model, embed_dim)

    def encode_backbone(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        p, kin, mask = batch["p_tilde"], batch["kin"], batch["mask"]
        B, L, _ = p.shape
        h_sp = self.cell_emb(aux["grid_ids"])
        h_st = self.struct_mlp(torch.cat([p, kin], dim=-1))
        alpha = torch.sigmoid(self.gate(torch.cat([h_sp, h_st], dim=-1)))
        h = alpha * h_sp + (1.0 - alpha) * h_st
        tok = torch.cat([self.cls_tok.expand(B, 1, -1), h], dim=1) + self.pe[:, : L + 1, :]
        pad_mask = torch.cat([torch.zeros((B, 1), device=p.device, dtype=torch.bool), ~mask], dim=1)
        out = self.encoder(tok, src_key_padding_mask=pad_mask)
        return out[:, 0, :]

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.out_proj(self.encode_backbone(batch, aux))


class ConvTrajBaseline(nn.Module):
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.conv1_in = nn.Conv1d(_PT_TOTAL_DIM, 128, kernel_size=3, padding=1)
        self.conv1_d1 = nn.Conv1d(128, 128, kernel_size=3, padding=1, dilation=1)
        self.conv1_d2 = nn.Conv1d(128, 128, kernel_size=3, padding=2, dilation=2)
        self.conv1_d4 = nn.Conv1d(128, 128, kernel_size=3, padding=4, dilation=4)
        self.bn1 = nn.BatchNorm1d(128)
        self.cnn2d = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fuse = nn.Sequential(nn.Linear(128 * 3, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, embed_dim))

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat_1d = torch.cat([batch["p_tilde"], batch["ch3"], batch["kin"]], dim=-1)
        mask = batch["mask"].unsqueeze(1).float()
        x = F.gelu(self.conv1_in(feat_1d.transpose(1, 2))) * mask
        r1 = F.gelu(self.conv1_d1(x))
        r2 = F.gelu(self.conv1_d2(x))
        r4 = F.gelu(self.conv1_d4(x))
        x = self.bn1((x + (r1 + r2 + r4) / 3.0) * mask) * mask
        mean_1d = x.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        max_1d = x.masked_fill(mask == 0, -1e4).max(dim=-1).values
        img_2d = self.cnn2d(aux["raster_2d"]).flatten(start_dim=1)
        return self.fuse(torch.cat([mean_1d, max_1d, img_2d], dim=-1))


class SIMformerBaseline(nn.Module):
    def __init__(self, embed_dim: int = 128, d_model: int = 160):
        super().__init__()
        freqs = (2.0 ** torch.arange(6, dtype=torch.float32)) * (math.pi / 1.25)
        self.register_buffer("freqs", freqs, persistent=False)
        self.in_mlp = nn.Sequential(
            nn.Linear(_PT_TOTAL_DIM + 24, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.attn_w = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.Linear(d_model * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, embed_dim))

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        p, mask = batch["p_tilde"], batch["mask"]
        B = p.shape[0]
        ang = p.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1)
        four = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(start_dim=-2)
        x = self.in_mlp(torch.cat([p, four, batch["ch3"], batch["kin"]], dim=-1))
        tokens = torch.cat([self.cls_tok.expand(B, 1, -1), x], dim=1)
        pad_mask = torch.cat([torch.zeros((B, 1), device=p.device, dtype=torch.bool), ~mask], dim=1)
        h = self.encoder(tokens, src_key_padding_mask=pad_mask)
        h_cls, h_pts = h[:, 0, :], h[:, 1:, :]
        scores = self.attn_w(h_pts).squeeze(-1).masked_fill(~mask, -1e9)
        h_att = (torch.softmax(scores, dim=-1).unsqueeze(-1) * h_pts).sum(dim=1)
        return self.head(torch.cat([h_cls, h_att], dim=-1))


class HiTJEPABaseline(nn.Module):
    def __init__(self, embed_dim: int = 128, d_model: int = 160):
        super().__init__()
        self.conv_k5 = nn.Conv1d(_PT_TOTAL_DIM, d_model, kernel_size=5, padding=2)
        self.conv_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.predictor = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.head = nn.Sequential(nn.Linear(d_model * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, embed_dim))

    def encode_seq(self, batch: Dict[str, torch.Tensor], span_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = batch["mask"]
        vis_mask = mask & (~span_mask) if span_mask is not None else mask
        mf_vis = vis_mask.unsqueeze(1).float()
        mf_all = mask.unsqueeze(-1).float()
        raw = torch.cat([batch["p_tilde"], batch["ch3"], batch["kin"]], dim=-1)
        raw = raw * vis_mask.unsqueeze(-1).to(dtype=raw.dtype)
        x = F.gelu(self.conv_k5(raw.transpose(1, 2))) * mf_vis
        x = self.conv_k3(x).transpose(1, 2) * mf_all
        if span_mask is not None:
            x = torch.where((span_mask & mask).unsqueeze(-1), self.mask_tok.to(x.dtype), x)
        return self.encoder(x, src_key_padding_mask=~mask)

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.encode_seq(batch, span_mask=None)
        mask = batch["mask"]
        mf = mask.unsqueeze(-1).float()
        h_mean = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        h_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        return self.head(torch.cat([h_mean, h_max], dim=-1))


class MovSemCLBaseline(nn.Module):
    def __init__(self, embed_dim: int = 128, d_model: int = 160):
        super().__init__()
        self.geo_mlp = nn.Sequential(nn.Linear(_PT_CH3_DIM, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())
        self.sem_mlp = nn.Sequential(nn.Linear(POINT_KIN_DIM, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())
        self.state_proto = nn.Linear(POINT_KIN_DIM, 8)
        self.state_emb = nn.Linear(8, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.08, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.proj_cl = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, embed_dim))
        self.head = nn.Linear(d_model * 2, embed_dim)

    def encode_backbone(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        g = self.geo_mlp(torch.cat([batch["p_tilde"], batch["ch3"]], dim=-1))
        s = self.sem_mlp(batch["kin"])
        st = self.state_emb(torch.softmax(self.state_proto(batch["kin"]), dim=-1))
        h = torch.cat([g, s], dim=-1) + 0.5 * st
        out = self.encoder(h, src_key_padding_mask=~batch["mask"])
        mf = batch["mask"].unsqueeze(-1).float()
        h_mean = (out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
        h_max = out.masked_fill(~batch["mask"].unsqueeze(-1), -1e4).max(dim=1).values
        return torch.cat([h_mean, h_max], dim=-1)

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.encode_backbone(batch))


class TrajAggBaseline(nn.Module):
    def __init__(self, embed_dim: int = 128, d_model: int = 128, n_slots: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(_PT_TOTAL_DIM, d_model)
        self.local_c3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.local_c7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.slots = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.05)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.bottleneck = nn.Sequential(nn.Linear(n_slots * d_model, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, embed_dim))

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([batch["p_tilde"], batch["ch3"], batch["kin"]], dim=-1)
        mask = batch["mask"]
        mf = mask.unsqueeze(-1).float()
        B = raw.shape[0]
        x = self.in_proj(raw) * mf
        xt = x.transpose(1, 2)
        x = (x + 0.5 * (F.gelu(self.local_c3(xt)) + F.gelu(self.local_c7(xt))).transpose(1, 2)) * mf
        h = self.encoder(x, src_key_padding_mask=~mask)
        pooled, _ = self.cross_attn(self.slots.expand(B, -1, -1), h, h, key_padding_mask=~mask)
        return self.bottleneck(pooled.flatten(start_dim=1))


class TrajSWAPCleanControl(nn.Module):
    def __init__(self, embed_dim: int = 128, d_model: int = 256):
        super().__init__()
        self.in_mlp = nn.Sequential(nn.Linear(_PT_TOTAL_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=512,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        dirs = torch.randn(d_model, 16)
        dirs = dirs / torch.linalg.norm(dirs, dim=0, keepdim=True).clamp(min=1e-8)
        self.register_buffer("rand_dirs", dirs)
        q_open = (torch.arange(16, dtype=torch.float32) + 0.5) / 16.0
        self.register_buffer("q_open", q_open)
        self.scalar_tanh = nn.Sequential(nn.Linear(TRAJ_SCALAR_DIM, 32), nn.Tanh())
        self.bottleneck = nn.Linear(16 * 16 + 32, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([batch["p_tilde"], batch["ch3"], batch["kin"]], dim=-1)
        mask = batch["mask"]
        B, L, _ = raw.shape
        h = self.encoder(self.in_mlp(raw), src_key_padding_mask=~mask)
        proj = h @ self.rand_dirs
        vals, _ = torch.sort(proj.masked_fill(~mask.unsqueeze(-1), 1e9), dim=1)
        cnts = mask.sum(dim=1).clamp(min=1).float()
        pos = self.q_open.view(1, 1, 16) * (cnts.view(B, 1, 1) - 1.0).clamp(min=0.0)
        idx_exp = pos.round().long().clamp(0, L - 1).expand(B, 16, 16).transpose(1, 2)
        q_feat = torch.gather(vals, dim=1, index=idx_exp).flatten(start_dim=1)
        sc_feat = self.scalar_tanh(batch["scalars"])
        z = self.bottleneck(torch.cat([q_feat, sc_feat], dim=-1))
        return z / torch.linalg.norm(z, dim=-1, keepdim=True).clamp(min=1e-8)


# =============================================================================
# Pretraining, Validation, & Supervised Loops (Strictly on train=[0, train_end))
# =============================================================================

def _augment_batch_view(
    batch: Dict[str, torch.Tensor], drop_prob: float = 0.20, noise_std: float = 0.015
) -> Dict[str, torch.Tensor]:
    out = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    out["p_tilde"] = out["p_tilde"] + torch.randn_like(out["p_tilde"]) * noise_std
    keep = (torch.rand_like(out["mask"].float()) > drop_prob) | (
        torch.arange(out["mask"].shape[1], device=out["mask"].device).unsqueeze(0) == 0
    )
    out["mask"] = out["mask"] & keep
    return out


def _eval_val_hr10(
    z_prefix: np.ndarray,
    val_sub_gt: np.ndarray,
    val_start: int,
    val_end: int,
) -> float:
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


def pretrain_contrastive_baseline(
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
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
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
            b_raw = _collate_store(store, b_idx, device=device)
            L_cur = b_raw["p_tilde"].shape[1]
            b_aux = _make_batch_aux(aux_np, b_idx, max_batch_len=L_cur, device=device)
            opt.zero_grad(set_to_none=True)

            if method == "hitjepa":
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
                    tgt = F.layer_norm(ema_model.encode_seq(b_raw, span_mask=None), (ema_model.head[0].in_features // 2,))
                ctx = model.encode_seq(b_raw, span_mask=span_mask)
                pred = model.predictor(ctx)
                active = span_mask & b_raw["mask"]
                vis_act = (~span_mask) & b_raw["mask"]
                std_reg = F.relu(1.0 - torch.sqrt(ctx[vis_act].var(dim=0) + 1e-4)).mean() if vis_act.sum() > 4 else pred.sum() * 0.0
                loss = (F.smooth_l1_loss(pred[active], tgt[active]) + 0.1 * std_reg) if active.any() else pred.sum() * 0.0
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for po, pt in zip(model.parameters(), ema_model.parameters()):
                        pt.data.mul_(0.992).add_(po.data, alpha=0.008)
            else:
                v1 = _augment_batch_view(b_raw, drop_prob=0.18, noise_std=0.01)
                v2 = _augment_batch_view(b_raw, drop_prob=0.25, noise_std=0.02)
                if method == "trajcl":
                    z1 = F.normalize(model.proj_cl(model.encode_backbone(v1, b_aux)), dim=-1)
                    z2 = F.normalize(model.proj_cl(model.encode_backbone(v2, b_aux)), dim=-1)
                else:
                    z1 = F.normalize(model.proj_cl(model.encode_backbone(v1)), dim=-1)
                    z2 = F.normalize(model.proj_cl(model.encode_backbone(v2)), dim=-1)
                logits = (z1 @ z2.T) / 0.10
                labels = torch.arange(len(b_idx), device=device)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()


@torch.no_grad()
def encode_all_baseline(
    model: nn.Module,
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    device: torch.device,
    batch_size: int = 256,
    end_idx: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    was_training = model.training
    model.eval()
    n_total = store.n_trajs if end_idx is None else min(store.n_trajs, int(end_idx))
    idx_all = np.arange(n_total, dtype=np.int64)
    lens = store.offsets[idx_all + 1] - store.offsets[idx_all]
    order = np.argsort(lens, kind="mergesort")
    out: Optional[np.ndarray] = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for s in range(0, n_total, batch_size):
        ord_sub = order[s : s + batch_size]
        b_idx = idx_all[ord_sub]
        b_raw = _collate_store(store, b_idx, device=device)
        b_aux = _make_batch_aux(aux_np, b_idx, max_batch_len=b_raw["p_tilde"].shape[1], device=device)
        z = model(b_raw, b_aux).float().cpu().numpy()
        if out is None:
            out = np.empty((n_total, z.shape[1]), dtype=np.float32)
        out[ord_sub] = z
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    if was_training:
        model.train()
    assert out is not None
    return out, float(elapsed)


def train_supervised_baseline(
    model: nn.Module,
    method: str,
    store: CompactedTrajectoryStore,
    aux_np: Dict[str, Any],
    dist_matrix: np.ndarray,
    train_end: int,
    val_end: int,
    device: torch.device,
    epochs: int = 25,
    anchor_batch_size: int = 24,
    k_cand: int = 24,
    lr: float = 3.5e-4,
    seed: int = 2021,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    train_mat = np.asarray(dist_matrix[:train_end, :train_end], dtype=np.float32)

    ra = rng.integers(0, train_end, size=40000)
    rb = rng.integers(0, train_end, size=40000)
    neq = ra != rb
    vals = train_mat[ra[neq], rb[neq]]
    vals = vals[np.isfinite(vals) & (vals > 0)]
    sigma_mu = float(np.median(vals)) if vals.size > 0 else 1.0

    tm_masked = train_mat.copy()
    np.fill_diagonal(tm_masked, np.inf)
    top128 = np.argpartition(tm_masked, kth=128, axis=1)[:, :128]
    pos_pool = np.zeros((train_end, 16), dtype=np.int64)
    semi_pool = np.zeros((train_end, 112), dtype=np.int64)
    for i in range(train_end):
        ord_i = top128[i, np.argsort(tm_masked[i, top128[i]])]
        pos_pool[i] = ord_i[:16]
        semi_pool[i] = ord_i[16:128]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val_hr10 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0
    val_sub = dist_matrix[:val_end, :val_end]

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_end)
        k_pos = k_cand // 3
        k_semi = k_cand // 3
        k_rand = k_cand - k_pos - k_semi

        for s in range(0, train_end, anchor_batch_size):
            b_anc = perm[s : s + anchor_batch_size]
            Ba = len(b_anc)
            cands = np.zeros((Ba, k_cand), dtype=np.int64)
            for i, a_id in enumerate(b_anc):
                p_sel = rng.choice(pos_pool[a_id], size=k_pos, replace=False)
                s_sel = rng.choice(semi_pool[a_id], size=k_semi, replace=False)
                r_sel = rng.integers(0, train_end, size=k_rand)
                r_sel = np.where(r_sel == a_id, (r_sel + 1) % train_end, r_sel)
                row_c = np.concatenate([p_sel, s_sel, r_sel])
                cands[i] = row_c[np.argsort(train_mat[a_id, row_c])]

            gt_d = np.take_along_axis(train_mat[b_anc], cands, axis=1) / sigma_mu
            flat = np.concatenate([b_anc, cands.reshape(-1)])
            uniq_ids, inv = np.unique(flat, return_inverse=True)
            b_u = _collate_store(store, uniq_ids, device=device)
            aux_u = _make_batch_aux(aux_np, uniq_ids, max_batch_len=b_u["p_tilde"].shape[1], device=device)

            opt.zero_grad(set_to_none=True)
            emb_u = model(b_u, aux_u)
            inv_t = torch.from_numpy(inv).to(device, dtype=torch.long)
            emb_anc = emb_u[inv_t[:Ba]]
            emb_cnd = emb_u[inv_t[Ba:]].view(Ba, k_cand, -1)

            d_pred = torch.sqrt(((emb_anc.unsqueeze(1) - emb_cnd) ** 2).sum(dim=-1) + 1e-12)
            gt_t = torch.from_numpy(gt_d).to(device, dtype=torch.float32)

            if method in ("neutraj", "trajgat"):
                sim_gt = torch.exp(-gt_t)
                sim_pr = torch.exp(-d_pred)
                loss_mse = F.mse_loss(sim_pr, sim_gt)
                margin = (gt_t[:, k_pos:] - gt_t[:, :k_pos].mean(dim=1, keepdim=True)).clamp(0.02, 0.25)
                loss_rk = F.relu(d_pred[:, :k_pos].mean(dim=1, keepdim=True) - d_pred[:, k_pos:] + margin).mean()
                loss = loss_mse + 0.5 * loss_rk
            elif method == "trajswap_clean":
                gap = gt_t.unsqueeze(1) - gt_t.unsqueeze(2)
                valid = (gap > 1e-5).float()
                logits = (d_pred.unsqueeze(2) - d_pred.unsqueeze(1) + 0.15 * valid) / 0.10
                loss_rk = (0.10 * F.softplus(logits) * valid).sum() / valid.sum().clamp(min=1.0)
                loss = loss_rk + 0.25 * F.huber_loss(d_pred, gt_t.clamp(max=2.0), delta=0.25)
            else:
                loss_iso = F.huber_loss(d_pred, gt_t, delta=0.25)
                gap = gt_t.unsqueeze(1) - gt_t.unsqueeze(2)
                valid = (gap > 1e-5).float()
                margin = (0.4 * gap).clamp(0.0, 0.25)
                logits = (d_pred.unsqueeze(2) - d_pred.unsqueeze(1) + margin) / 0.10
                loss_rk = (0.10 * F.softplus(logits) * valid).sum() / valid.sum().clamp(min=1.0)
                loss = loss_iso + 0.5 * loss_rk

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        if ep % 5 == 0 or ep == epochs:
            z_val, _ = encode_all_baseline(model, store, aux_np, device=device, end_idx=val_end)
            v_hr10 = _eval_val_hr10(z_val[:val_end], val_sub, val_start=train_end, val_end=val_end)
            if v_hr10 > best_val_hr10:
                best_val_hr10 = v_hr10
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    z_best, enc_sec = encode_all_baseline(model, store, aux_np, device=device)
    return z_best, sigma_mu, {
        "best_epoch": best_ep,
        "best_val_hr10": best_val_hr10,
        "encode_all_sec": enc_sec,
    }


def run_single_baseline(
    method: str,
    dataset: str,
    metric: str,
    seed: int,
    corpus: RawTrajectoryCorpus,
    normalizer: IsotropicNormalizer,
    store: CompactedTrajectoryStore,
    ct128: np.ndarray,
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

    if method == "coord_sw2":
        t_e0 = time.perf_counter()
        z_raw = compute_coord_sw2_embeddings(
            store, normalizer, n_dirs=16, n_quantiles=embed_dim // 16, seed=seed
        )
        d_tr = np.linalg.norm(z_raw[ra[neq][:5000]] - z_raw[rb[neq][:5000]], axis=1)
        scale_c = float(np.median(vals[:5000]) / max(np.median(d_tr) * sigma_mu, 1e-8))
        z_all = (z_raw * scale_c).astype(np.float32)
        train_info = {"encode_all_sec": time.perf_counter() - t_e0, "best_epoch": 0}
    elif method == "coord_transport":
        t_e0 = time.perf_counter()
        z_raw = ct128.copy()
        d_tr = np.linalg.norm(z_raw[ra[neq][:5000]] - z_raw[rb[neq][:5000]], axis=1)
        scale_c = float(np.median(vals[:5000]) / max(np.median(d_tr) * sigma_mu, 1e-8))
        z_all = (z_raw * scale_c).astype(np.float32)
        train_info = {"encode_all_sec": time.perf_counter() - t_e0, "best_epoch": 0}
    else:
        if method == "neutraj":
            model: nn.Module = NeuTrajBaseline(embed_dim=embed_dim).to(device)
        elif method == "trajgat":
            model = TrajGATBaseline(n_qtree_cells=int(aux_np["n_qtree_cells"]), embed_dim=embed_dim).to(device)
        elif method == "trajcl":
            model = TrajCLBaseline(embed_dim=embed_dim).to(device)
            pretrain_contrastive_baseline(model, "trajcl", store, aux_np, train_end, device, epochs=20, seed=seed)
        elif method == "convtraj":
            model = ConvTrajBaseline(embed_dim=embed_dim).to(device)
        elif method == "simformer":
            model = SIMformerBaseline(embed_dim=embed_dim).to(device)
        elif method == "hitjepa":
            model = HiTJEPABaseline(embed_dim=embed_dim).to(device)
            pretrain_contrastive_baseline(model, "hitjepa", store, aux_np, train_end, device, epochs=20, seed=seed)
        elif method == "movsemcl":
            model = MovSemCLBaseline(embed_dim=embed_dim).to(device)
            pretrain_contrastive_baseline(model, "movsemcl", store, aux_np, train_end, device, epochs=20, seed=seed)
        elif method == "trajagg":
            model = TrajAggBaseline(embed_dim=embed_dim).to(device)
        elif method == "trajswap_clean":
            model = TrajSWAPCleanControl(embed_dim=embed_dim).to(device)
        else:
            raise ValueError(f"Unknown baseline method: {method}")

        z_all, sigma_mu, train_info = train_supervised_baseline(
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
        "dataset": dataset,
        "metric": metric,
        "coord_only": store.coord_only,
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
        f"[BASELINE {run_tag}] ({wall_sec:.1f}s) HR@10={t_all['HR@10']:.4f} "
        f"HR@50={t_all['HR@50']:.4f} R10@50={t_all['R10@50']:.4f} MRR={t_all['MRR']:.4f} "
        f"Spearman={t_all['Spearman']:.4f} MAE={t_all['MAE']:.5f} | PQ16_HR@10={pq16.get('PQ16_HR@10', -1.0):.4f}",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Matched D=128 Zero-Leakage Baseline Runner")
    ap.add_argument("--dataset", type=str, required=True, help="porto | tdrive | geolife")
    ap.add_argument("--methods", nargs="+", default=ALL_BASELINES, help="Subset of baselines or 'all'")
    ap.add_argument("--metrics", nargs="+", default=["dtw", "hausdorff", "frechet", "erp"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2021, 2022, 2023])
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--train-end", type=int, default=6000)
    ap.add_argument("--val-end", type=int, default=7000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--full-kinematics", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--save-per-query", action="store_true", default=True)
    ap.add_argument("--data-dir", type=str, default=str(_HERE / "data"))
    ap.add_argument("--results-root", type=str, default=str(_HERE / "results" / "baselines"))
    args = ap.parse_args()

    methods = ALL_BASELINES if args.methods == ["all"] else [m.lower() for m in args.methods]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus, normalizer, store, ct128 = prepare_or_load_dataset_cache(
        dataset=args.dataset,
        data_root=Path(args.data_dir),
        train_end=args.train_end,
        max_len=args.max_len,
        coord_only=not args.full_kinematics,
    )
    aux_np = build_spatial_aux_features(store)
    results_root = Path(args.results_root)

    for metric in [m.lower() for m in args.metrics]:
        dist_mat = load_gt_distance_matrix(args.dataset, metric, Path(args.data_dir))
        for method in methods:
            seed_list = [args.seeds[0]] if method == "coord_transport" else args.seeds
            for seed in seed_list:
                run_tag = f"{method}_{args.dataset}_{metric}_s{seed}"
                out_json = results_root / run_tag / "metrics.json"
                if args.skip_existing and out_json.exists():
                    print(f"[SKIP] {out_json} already exists.", flush=True)
                    continue
                run_single_baseline(
                    method=method,
                    dataset=args.dataset,
                    metric=metric,
                    seed=seed,
                    corpus=corpus,
                    normalizer=normalizer,
                    store=store,
                    ct128=ct128,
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
