"""
Stage-1 Distance-Free Self-Supervised Hybrid Pretraining for TrajMIQ v2.6 (PVLDB Vol. 20).

Zero ground-truth trajectory distances (Hausdorff / DTW / Frechet / ERP) are ever
loaded, computed, or inspected in Stage 1 — neither in the training objective nor
in validation checkpoint selection.

Unified Single-Forward `Stage1PretrainWrapper` (DDP-safe):
  1. View-A (Visible-Only Masked Span I-JEPA + Set-JEPA + 2D Scale Regression):
     - Endpoints `{0, L-1}` are ALWAYS kept visible for `L >= 3` (`|V| >= 2, |M| >= 1`).
       For `L <= 2`, `|M| = 0` (excluded from masked token losses; zero differentiable fallback).
     - `JEPACrossAttnPredictor` (2-layer 1D `s_bar` RoPE cross-attention) predicts
       stopped-gradient full-trajectory `EMA h_seq[M]` from `h_seq_vis` + `s_bar[M]` only.
     - `SetJEPACrossAttnPredictor` (1-layer 2D Hexagonal RoPE cross-attention) predicts
       stopped-gradient `EMA h_set[M]` from `h_set_vis` (`h_set_vis` recomputed strictly
       on visible points so zero masked coordinates leak).
     - 2D `scale_head` Huber MLP on visible `h_cls` predicts `[log1p(L_raw), log1p(L_arc)]`.
  2. View-B (Unmasked Subsampled Student, keep-rate `r ~ Uniform[0.65, 0.95]`):
     - Recomputes subsampled trajectory geometry in FP32 on device (`recompute_subsequence_features_torch`).
     - Aligns learned shape blocks `{B2..B9, B15}` to `sg(Psi_ema(T_full))` and aligns
       unit-length-normalized `B14` residual `f_res(h_cls_sub)` to `sg(f_res_ema(h_cls_full))`.
     - Rank-0 Haar-QR Broadcast Sliced Epps-Pulley + Variance Hinge on BOTH unsorted
       `h_seq[valid]` (`d_model=256`) and unsorted `h_set[valid]` (`d_set=128`).
  3. Post-EMA Polar Stiefel Retraction (`ema_model.retract_all_stiefel()`) after every
     stepped EMA update (`tau: 0.992 -> 0.9995`), keeping EMA teacher frames on `St(n, p)`.
  4. Heterogeneous GPU DDP AMP synchronization (`cluster_supports_native_bf16`) +
     unified `TrajMIQHybridOptimizer` sharing `GradScaler` `found_inf`.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from .head import (
    TrajMIQHybridOptimizer,
    TrajMIQModel,
    device_supports_fast_amp,
    device_supports_native_bf16,
)
from .preprocess import CompactedTrajectoryStore, recompute_subsequence_features_torch


# ---------------------------------------------------------------------------
# Distributed Precision & Differentiable Reduction Helpers
# ---------------------------------------------------------------------------

def cluster_supports_fast_amp(device: torch.device) -> bool:
    """
    Synchronize via `ReduceOp.MIN` whether ALL DDP ranks have Volta+ Tensor Cores (`>= sm_70`).
    If any rank is Pascal `sm_61` (GTX 1080 Ti, 1/64-rate FP16), disable AMP across all ranks.
    """
    local_ok = int(device_supports_fast_amp(device))
    if dist.is_available() and dist.is_initialized() and device.type == "cuda":
        flag = torch.tensor([local_ok], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(int(flag.item()) == 1)
    return bool(local_ok == 1)


def cluster_supports_native_bf16(device: torch.device) -> bool:
    """
    Query the rank's assigned CUDA device capability and synchronize via `ReduceOp.MIN`
    across all DDP ranks so mixed clusters (e.g. L40S sm_89 + 1080 Ti sm_61) agree on
    one uniform AMP mode (`BF16` iff ALL ranks >= sm_80, else `FP16 + GradScaler`).
    """
    local_ok = int(device_supports_native_bf16(device))
    if dist.is_available() and dist.is_initialized() and device.type == "cuda":
        flag = torch.tensor([local_ok], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(int(flag.item()) == 1)
    return bool(local_ok == 1)


def _ddp_sum_tensor(x: torch.Tensor) -> torch.Tensor:
    """Differentiable SUM all-reduce across DDP ranks."""
    if dist.is_available() and dist.is_initialized():
        from torch.distributed.nn import ReduceOp
        from torch.distributed.nn import all_reduce as functional_all_reduce
        return functional_all_reduce(x, op=ReduceOp.SUM)
    return x


@torch.no_grad()
def _sample_haar_qr_slices(dim: int, n_slices: int, device: torch.device) -> torch.Tensor:
    """
    Generate `(dim, n_slices)` Haar-distributed orthonormal slice directions in FP32 on
    Rank 0 via sign-stabilized QR (`torch.where(diag(R) >= 0, 1.0, -1.0)`) and broadcast
    to all DDP ranks so every rank projects onto identical unit directions.
    """
    with torch.amp.autocast("cuda", enabled=False):
        dirs = torch.empty((dim, n_slices), dtype=torch.float32, device=device)
        is_dist = dist.is_available() and dist.is_initialized()
        is_rank0 = (not is_dist) or (dist.get_rank() == 0)
        if is_rank0:
            n_blocks = math.ceil(n_slices / float(dim))
            qs = []
            for _ in range(n_blocks):
                g = torch.randn((dim, dim), dtype=torch.float32, device=device)
                q, r = torch.linalg.qr(g, mode="reduced")
                diag_r = torch.diagonal(r, dim1=-2, dim2=-1)
                signs = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
                qs.append(q * signs.unsqueeze(-2))
            full_q = torch.cat(qs, dim=1)[:, :n_slices].contiguous()
            dirs.copy_(full_q)
        if is_dist:
            dist.broadcast(dirs, src=0)
        return dirs


class SlicedEppsPulleyPointReg(nn.Module):
    """
    Rank-0 Haar-QR Broadcast Sliced Epps-Pulley characteristic-function isotropy +
    global-count-weighted variance hinge applied STRICTLY to unsorted valid point
    embeddings (`h_seq[valid]` and `h_set[valid]`) in FP32.
    """

    def __init__(
        self,
        dim: int = 256,
        n_slices: int = 64,
        t_max: float = 3.0,
        n_pts: int = 17,
        max_tokens_per_rank: int = 4096,
    ):
        super().__init__()
        self.dim = int(dim)
        self.n_slices = int(n_slices)
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        t = torch.linspace(0.0, t_max, n_pts, dtype=torch.float32)
        dt = t_max / float(n_pts - 1)
        w = torch.full((n_pts,), 2.0 * dt, dtype=torch.float32)
        w[0] = dt
        w[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weights", w * phi, persistent=False)

    def forward(self, h_valid: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            n_loc = int(h_valid.shape[0])
            if n_loc > self.max_tokens_per_rank:
                perm = torch.randperm(n_loc, device=h_valid.device)[:self.max_tokens_per_rank]
                x = h_valid[perm].float()
            else:
                x = h_valid.float()

            cnt_loc = torch.tensor(float(x.shape[0]), dtype=torch.float32, device=x.device)
            cnt_glob = _ddp_sum_tensor(cnt_loc).clamp(min=1.0)
            if float(cnt_glob.item()) < 16.0:
                return h_valid.float().sum() * 0.0

            # Global mean & variance across all DDP ranks (world_size-invariant!)
            sum_x = _ddp_sum_tensor(x.sum(dim=0))
            mean_x = sum_x / cnt_glob
            xc = x - mean_x.unsqueeze(0)
            sum_sq = _ddp_sum_tensor(xc.square().sum(dim=0))
            var_x = sum_sq / cnt_glob
            std_x = torch.sqrt(var_x + 1e-4)
            var_hinge = F.relu(1.0 - std_x).mean()

            dirs = _sample_haar_qr_slices(self.dim, self.n_slices, device=x.device)
            z = (xc / std_x.clamp(min=0.1).unsqueeze(0)) @ dirs  # (N_sub, K)
            z_t = z.unsqueeze(-1) * self.t.view(1, 1, -1)        # (N_sub, K, n_pts)

            cos_sum = _ddp_sum_tensor(torch.cos(z_t).sum(dim=0))
            sin_sum = _ddp_sum_tensor(torch.sin(z_t).sum(dim=0))
            cos_m = cos_sum / cnt_glob
            sin_m = sin_sum / cnt_glob

            err = (cos_m - self.phi.unsqueeze(0)).square() + sin_m.square()
            ep_loss = (err @ self.weights).mean()
            return var_hinge + ep_loss


# ---------------------------------------------------------------------------
# Masking & Subsampling Samplers (Strict `L >= 3` Contract)
# ---------------------------------------------------------------------------

def sample_jepa_span_mask(
    valid_mask: torch.Tensor,
    mask_ratio: float = 0.35,
    n_spans: int = 2,
) -> torch.Tensor:
    """
    Sample contiguous interior masked spans while ALWAYS keeping endpoints `{0, Lb-1}`
    visible (`je_mask=False`).
      - For `Lb >= 3`: `|V| >= 2` and `|M| >= 1`.
      - For `Lb <= 2`: `|M| = 0` (all valid points remain visible).
    """
    B, L = valid_mask.shape
    je_mask = torch.zeros((B, L), device=valid_mask.device, dtype=torch.bool)
    lengths = valid_mask.sum(dim=1)

    for b in range(B):
        Lb = int(lengths[b].item())
        if Lb <= 2:
            continue
        if Lb < 5:
            je_mask[b, Lb // 2] = True
            continue
        total_mask = max(1, min(Lb - 2, int(round(Lb * mask_ratio))))
        span_len = max(1, total_mask // n_spans)
        for s_idx in range(n_spans):
            seg_lo = 1 + (s_idx * (Lb - 2)) // n_spans
            seg_hi = 1 + ((s_idx + 1) * (Lb - 2)) // n_spans
            max_start = max(seg_lo, seg_hi - span_len)
            start = int(torch.randint(seg_lo, max_start + 1, (1,), device=valid_mask.device).item())
            end = min(Lb - 1, start + span_len)
            je_mask[b, start:end] = True
        # Guarantee at least 1 interior masked point for Lb >= 3
        if not bool(je_mask[b, :Lb].any()):
            je_mask[b, Lb // 2] = True
    return je_mask & valid_mask


def sample_viewb_subsequence_mask(
    valid_mask: torch.Tensor,
    keep_lo: float = 0.65,
    keep_hi: float = 0.95,
) -> torch.Tensor:
    """
    Sample View-B unmasked vertex subsample mask keeping endpoints `{0, Lb-1}` and
    `r ~ Uniform[keep_lo, keep_hi]` of interior vertices.
    """
    B, L = valid_mask.shape
    device = valid_mask.device
    lengths = valid_mask.sum(dim=1)
    rates = torch.empty((B, 1), device=device, dtype=torch.float32).uniform_(keep_lo, keep_hi)
    rand_u = torch.rand((B, L), device=device, dtype=torch.float32)
    keep = (rand_u < rates) & valid_mask
    keep[:, 0] = valid_mask[:, 0]
    last_idx = (lengths - 1).clamp(min=0).unsqueeze(1)
    keep.scatter_(1, last_idx, torch.gather(valid_mask, 1, last_idx))
    return keep & valid_mask


# ---------------------------------------------------------------------------
# Unified Single-Forward Stage-1 Wrapper (`ddp_model` wraps THIS once!)
# ---------------------------------------------------------------------------

class Stage1PretrainWrapper(nn.Module):
    """
    Executes View-A (masked I-JEPA + Set-JEPA + 2D scale regression) AND View-B
    (unmasked subsampled Head block consistency + B14 residual alignment + Sliced
    Epps-Pulley isotropy on `h_seq` and `h_set`) inside ONE `forward()` call so
    PyTorch DDP sees every active parameter exactly once per backward pass!
    """

    SHAPE_ALIGN_BLOCKS = (2, 3, 4, 5, 6, 7, 8, 9, 15)

    def __init__(self, model: TrajMIQModel):
        super().__init__()
        self.model = model
        self.seq_reg = SlicedEppsPulleyPointReg(dim=model.d_model, n_slices=64)
        self.set_reg = SlicedEppsPulleyPointReg(dim=model.d_set, n_slices=48)

    def forward(
        self,
        b: Dict[str, torch.Tensor],
        je_mask: torch.Tensor,
        sub_batch: Dict[str, torch.Tensor],
        ema_seq_norm: torch.Tensor,
        ema_set_norm: torch.Tensor,
        ema_blocks: list[torch.Tensor],
        ema_b14_res: torch.Tensor,
        amp_dtype: torch.dtype,
        use_amp: bool,
        w_jepa: float = 1.0,
        w_set_jepa: float = 0.5,
        w_scale: float = 0.15,
        w_anticollapse: float = 0.05,
        w_consistency: float = 0.10,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m = self.model

        # ---- View A: Visible-only masked Backbone + Cross-Attn Predictors ----
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            ctx_bb = m.backbone(
                b["p_tilde"],
                b["ch3"],
                b["kin"],
                b["scalars"],
                b["mask"],
                je_mask=je_mask,
                p_iso=b["p_iso"],
            )

        with torch.amp.autocast("cuda", enabled=False):
            m_counts = je_mask.sum(dim=1)                  # (B,)
            Sm = int(m_counts.max().item())
            B = int(je_mask.shape[0])

            if Sm > 0:
                m_idx = torch.argsort((~je_mask).int(), dim=1, stable=True)[:, :Sm]
                mask_m = torch.arange(Sm, device=je_mask.device).unsqueeze(0) < m_counts.unsqueeze(1)
                seq_denom = (b["mask"].sum(dim=1) - 1).clamp(min=1).float().unsqueeze(1)
                pos_vis = (ctx_bb["vis_idx"].float() / seq_denom) * ctx_bb["mask_vis"].float()
                pos_tgt = (m_idx.float() / seq_denom) * mask_m.float()
                p_tilde_tgt = (
                    torch.gather(b["p_tilde"].float(), 1, m_idx.unsqueeze(-1).expand(B, Sm, 2))
                    * mask_m.unsqueeze(-1).float()
                )
            else:
                m_idx = None
                mask_m = None
                pos_vis = None
                pos_tgt = None
                p_tilde_tgt = None

        if Sm > 0 and mask_m is not None and m_idx is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pred_seq_m = m.jepa_cross_predictor(
                    ctx_bb["h_seq_vis"], pos_vis, ctx_bb["mask_vis"], pos_tgt
                )
                pred_set_m = m.set_jepa_predictor(
                    ctx_bb["h_set_vis"], ctx_bb["p_tilde_vis"], ctx_bb["mask_vis"], p_tilde_tgt
                )
            with torch.amp.autocast("cuda", enabled=False):
                pred_seq_n = F.layer_norm(pred_seq_m.float(), (m.d_model,))
                pred_set_n = F.layer_norm(pred_set_m.float(), (m.d_set,))
                tgt_seq_m = torch.gather(
                    ema_seq_norm, 1, m_idx.unsqueeze(-1).expand(B, Sm, m.d_model)
                )
                tgt_set_m = torch.gather(
                    ema_set_norm, 1, m_idx.unsqueeze(-1).expand(B, Sm, m.d_set)
                )
                l_jepa_seq = F.smooth_l1_loss(pred_seq_n[mask_m], tgt_seq_m[mask_m], beta=0.5)
                l_jepa_set = F.smooth_l1_loss(pred_set_n[mask_m], tgt_set_m[mask_m], beta=0.5)
                l_jepa = w_jepa * l_jepa_seq + w_set_jepa * l_jepa_set
        else:
            l_jepa = ctx_bb["h_cls"].float().sum() * 0.0

        # 2D Scale regression from visible h_cls -> [log1p(L_raw), log1p(L_arc)]
        with torch.amp.autocast("cuda", enabled=False):
            scale_pred_vis = m.scale_head(ctx_bb["h_cls"].float())
            scale_true_full = b["scalars"][:, 4:6].float()
            l_scale_vis = F.huber_loss(scale_pred_vis, scale_true_full, delta=0.5)

        # ---- View B: Unmasked Subsampled Student Backbone + Head ----
        is_v3 = bool(getattr(m, "v3_mode", False))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            sub_bb = m.backbone(
                sub_batch["p_tilde"],
                sub_batch["ch3"],
                sub_batch["kin"],
                sub_batch["scalars"],
                sub_batch["mask"],
                je_mask=None,
                p_iso=sub_batch["p_iso"],
                bidirectional_parity=is_v3,
            )

        with torch.amp.autocast("cuda", enabled=False):
            _, sub_blocks = m.head(
                sub_bb,
                sub_batch["ch3"],
                sub_batch["scalars"],
                sub_batch["mask"],
                p_iso=sub_batch["p_iso"],
                m_trap=sub_batch["m_trap"],
                raw_mbr_iso=sub_batch["raw_mbr_iso"],
                raw_b14=sub_batch["raw_b14"],
            )
            scale_pred_sub = m.scale_head(sub_bb["h_cls"].float())
            scale_true_sub = sub_batch["scalars"][:, 4:6].float()
            l_scale = 0.5 * (l_scale_vis + F.huber_loss(scale_pred_sub, scale_true_sub, delta=0.5))

            # Learned shape blocks {B2..B9, B15} + unit-length B14 residual alignment
            stu_shape = torch.cat([sub_blocks[idx] for idx in self.SHAPE_ALIGN_BLOCKS], dim=-1)
            tch_shape = torch.cat([ema_blocks[idx].detach() for idx in self.SHAPE_ALIGN_BLOCKS], dim=-1)
            l_cons_shape = F.huber_loss(stu_shape, tch_shape, delta=0.5)

            stu_b14_res = m.head.compute_b14_residual(
                sub_bb["h_cls_even"] if is_v3 else sub_bb["h_cls"]
            )
            l_cons_b14 = F.huber_loss(stu_b14_res, ema_b14_res.detach(), delta=0.5)
            l_cons = l_cons_shape + 0.5 * l_cons_b14

            # Sliced Epps-Pulley + Variance Hinge on unsorted valid tokens of BOTH branches
            sub_valid = sub_batch["mask"]
            l_anti_seq = self.seq_reg(sub_bb["h_seq"].float()[sub_valid])
            l_anti_set = self.set_reg(sub_bb["h_set"].float()[sub_valid])
            l_anti = 0.5 * (l_anti_seq + l_anti_set)

            total_loss = (
                l_jepa
                + w_scale * l_scale
                + w_anticollapse * l_anti
                + w_consistency * l_cons
            )
            metrics = {
                "total": total_loss.detach(),
                "jepa": l_jepa.detach(),
                "scale": l_scale.detach(),
                "anti": l_anti.detach(),
                "cons": l_cons.detach(),
            }
            return total_loss, metrics


# ---------------------------------------------------------------------------
# 100% Distance-Free Stage-1 Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_stage1_distance_free(
    model: TrajMIQModel,
    store: CompactedTrajectoryStore,
    val_range: Tuple[int, int],
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, float]:
    """
    100% Distance-Free Stage-1 Validation (GATE 5 & GATE 6):
      1. Prefix-Retrieval Recall@1 and Recall@5: encode first-60% prefix vs full
         100% trajectories across `val_range` under raw Euclidean distance.
      2. Scale Preservation Pearson r: correlate `scale_head(h_cls)` from masked
         context with true full-trajectory `[log1p(L_raw), log1p(L_arc)]`.
      3. Stiefel orthogonality max error `||U^T U - I||_F`.
    """
    was_training = model.training
    model.eval()

    val_ids = list(range(int(val_range[0]), int(val_range[1])))
    full_embs, pref_embs = [], []
    pred_scales, true_scales = [], []

    use_bf16 = device_supports_native_bf16(device)
    fork_devs = [device] if device.type == "cuda" else []

    with torch.random.fork_rng(devices=fork_devs):
        torch.manual_seed(2027)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(2027)
        for start in range(0, len(val_ids), batch_size):
            chunk = val_ids[start:start + batch_size]

            b_full_np = store.collate_indices(chunk, reverse=False, prefix_frac=None)
            b_full = {k: torch.from_numpy(v).to(device) for k, v in b_full_np.items()}
            emb_f = model.get_embedding(b_full, metric=None, use_bf16_backbone=use_bf16)
            full_embs.append(emb_f.float().cpu())

            je_m = sample_jepa_span_mask(b_full["mask"], mask_ratio=0.30, n_spans=2)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                bb_ctx = model.backbone(
                    b_full["p_tilde"], b_full["ch3"], b_full["kin"],
                    b_full["scalars"], b_full["mask"], je_mask=je_m, p_iso=b_full["p_iso"],
                )
            s_pred = model.scale_head(bb_ctx["h_cls"].float())
            s_true = b_full["scalars"][:, 4:6].float()  # [log1p(L_raw), log1p(L_arc)]
            pred_scales.append(s_pred.cpu())
            true_scales.append(s_true.cpu())

            b_pref_np = store.collate_indices(chunk, reverse=False, prefix_frac=0.60)
            b_pref = {k: torch.from_numpy(v).to(device) for k, v in b_pref_np.items()}
            emb_p = model.get_embedding(b_pref, metric=None, use_bf16_backbone=use_bf16)
            pref_embs.append(emb_p.float().cpu())

    full_mat = torch.cat(full_embs, dim=0)
    pref_mat = torch.cat(pref_embs, dim=0)
    dists = torch.cdist(pref_mat, full_mat, p=2.0)
    ranks = torch.argsort(dists, dim=1)
    target = torch.arange(len(val_ids)).unsqueeze(1)
    r1 = float((ranks[:, :1] == target).any(dim=1).float().mean().item())
    r5 = float((ranks[:, :5] == target).any(dim=1).float().mean().item())

    ps = torch.cat(pred_scales, dim=0).numpy()
    ts = torch.cat(true_scales, dim=0).numpy()
    r_lraw = float(stats.pearsonr(ps[:, 0], ts[:, 0])[0]) if (np.std(ps[:, 0]) > 1e-8 and np.std(ts[:, 0]) > 1e-8) else 0.0
    r_larc = float(stats.pearsonr(ps[:, 1], ts[:, 1])[0]) if (np.std(ps[:, 1]) > 1e-8 and np.std(ts[:, 1]) > 1e-8) else 0.0

    ortho_err = model.head.max_stiefel_ortho_error()
    if was_training:
        model.train()

    return {
        "prefix_r1": r1,
        "prefix_r5": r5,
        "scale_pearson_lraw": r_lraw,
        "scale_pearson_larc": r_larc,
        "max_stiefel_ortho_err": ortho_err,
    }


# ---------------------------------------------------------------------------
# Main Stage-1 Pretraining Loop
# ---------------------------------------------------------------------------

def train_stage1(
    model: nn.Module,
    store: CompactedTrajectoryStore,
    train_range: Tuple[int, int],
    val_range: Tuple[int, int],
    out_dir: Path,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.03,
    w_jepa: float = 1.0,
    w_set_jepa: float = 0.5,
    w_scale: float = 0.15,
    w_anticollapse: float = 0.05,
    w_consistency: float = 0.10,
    w_orient: float = 0.0,  # Ignored: parity is exact by block algebra in TrajMIQ v2.6
    seed: int = 2021,
    rank: int = 0,
    world_size: int = 1,
) -> Path:
    """
    Execute Stage-1 distance-free hybrid JEPA pretraining and return path to `stage1_best.pt`.
    """
    del w_orient  # L_orient is completely eliminated in TrajMIQ v2.6
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model: TrajMIQModel = model.module if hasattr(model, "module") else model  # type: ignore[assignment]
    if raw_model.v3_mode and device.type == "cuda":
        total_vram = torch.cuda.get_device_properties(device).total_memory
        if total_vram < 14 * (1024 ** 3) and batch_size > 32:
            batch_size = 32

    wrapper_raw = Stage1PretrainWrapper(raw_model).to(device)
    is_ddp = dist.is_available() and dist.is_initialized() and world_size > 1
    if is_ddp:
        dev_id = device.index if device.index is not None else torch.cuda.current_device()
        wrapper: nn.Module = torch.nn.parallel.DistributedDataParallel(
            wrapper_raw,
            device_ids=[dev_id],
            output_device=dev_id,
            find_unused_parameters=True,
        )
    else:
        wrapper = wrapper_raw

    # Construct EMA teacher AFTER DDP broadcast so all ranks start bit-identical!
    ema_model = copy.deepcopy(raw_model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.retract_all_stiefel()

    optimizer = TrajMIQHybridOptimizer.from_model(
        raw_model,
        lr_backbone=lr,
        lr_head=lr,
        lr_stiefel=lr,
        lr_gates=lr,
        weight_decay=weight_decay,
        ambient_stiefel=bool(getattr(raw_model, "v3_mode", False)),
    )
    warmup_epochs = min(5, max(1, epochs // 10))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Synchronize AMP precision mode across potentially heterogeneous DDP GPUs
    # (`sm_61` GTX 1080 Ti disables AMP to avoid 1/64-rate Pascal FP16 slowdown)
    use_amp = cluster_supports_fast_amp(device)
    use_bf16 = cluster_supports_native_bf16(device) if use_amp else False
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (not use_bf16)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_scaler)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_scaler)
    )

    all_train_ids = np.arange(int(train_range[0]), int(train_range[1]), dtype=np.int64)
    best_score = -1e9
    best_ckpt_path = out_dir / "stage1_best.pt"
    history = []

    g_iso_t = torch.tensor(store.normalizer.erp_gap_iso, dtype=torch.float32, device=device)
    per_step = batch_size * world_size
    n_steps_est = max(1, len(all_train_ids) // max(1, per_step))
    total_steps = epochs * n_steps_est
    global_step = 0

    for ep in range(epochs):
        t_ep = time.time()
        wrapper.train()

        rng = np.random.default_rng(seed + ep * 1009)
        perm = rng.permutation(all_train_ids)
        if len(perm) < per_step:
            perm = np.tile(perm, math.ceil(per_step / max(1, len(perm))))
        n_steps = max(1, len(perm) // per_step)
        perm = perm[:n_steps * per_step].reshape(n_steps, world_size, batch_size)

        ep_losses = {"total": 0.0, "jepa": 0.0, "scale": 0.0, "anti": 0.0, "cons": 0.0}

        for step_i in range(n_steps):
            batch_ids = perm[step_i, rank].tolist()
            b_np = store.collate_indices(batch_ids, reverse=False, prefix_frac=None)
            b = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}

            # Sample View-A span mask & View-B unmasked subsequence features on device
            je_mask = sample_jepa_span_mask(b["mask"], mask_ratio=0.35, n_spans=2)
            keep_mask = sample_viewb_subsequence_mask(b["mask"], keep_lo=0.65, keep_hi=0.95)
            sub_batch = recompute_subsequence_features_torch(
                p_iso=b["p_iso"],
                ch3_orig=b["ch3"],
                scalars_orig=b["scalars"],
                keep_mask=keep_mask,
                r_clip=store.normalizer.r_clip,
                l0_scale=store.normalizer.l0_scale,
                l_arc0_scale=store.normalizer.l_arc0_scale,
                t0_scale=store.normalizer.t0_scale,
                v0_scale=store.normalizer.v0_scale,
                g_iso=g_iso_t,
                coord_only=raw_model.coord_only,
            )

            optimizer.zero_grad(set_to_none=True)

            # 1. EMA Teacher Forward on full unmasked trajectory
            is_v3_ema = bool(getattr(ema_model, "v3_mode", False))
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    ema_bb = ema_model.backbone(
                        b["p_tilde"], b["ch3"], b["kin"], b["scalars"], b["mask"],
                        je_mask=None, p_iso=b["p_iso"],
                        bidirectional_parity=is_v3_ema,
                    )
                with torch.amp.autocast("cuda", enabled=False):
                    _, ema_blocks = ema_model.head(
                        ema_bb, b["ch3"], b["scalars"], b["mask"],
                        p_iso=b["p_iso"], m_trap=b["m_trap"],
                        raw_mbr_iso=b["raw_mbr_iso"], raw_b14=b["raw_b14"],
                    )
                    ema_seq_norm = F.layer_norm(ema_bb["h_seq"].float(), (raw_model.d_model,))
                    ema_set_norm = F.layer_norm(ema_bb["h_set"].float(), (raw_model.d_set,))
                    ema_b14_res = ema_model.head.compute_b14_residual(
                        ema_bb["h_cls_even"] if is_v3_ema else ema_bb["h_cls"]
                    )

            # 2. Single Student DDP Forward (View-A + View-B combined)
            loss, step_m = wrapper(
                b=b,
                je_mask=je_mask,
                sub_batch=sub_batch,
                ema_seq_norm=ema_seq_norm,
                ema_set_norm=ema_set_norm,
                ema_blocks=ema_blocks,
                ema_b14_res=ema_b14_res,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
                w_jepa=w_jepa,
                w_set_jepa=w_set_jepa,
                w_scale=w_scale,
                w_anticollapse=w_anticollapse,
                w_consistency=w_consistency,
            )

            if use_scaler:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                ok_local = 1 if torch.isfinite(grad_norm) else 0
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    ok_t = torch.tensor(ok_local, device=device, dtype=torch.int32)
                    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                    ok_local = int(ok_t.item())
                if ok_local == 1:
                    scaler.step(optimizer)
                scaler.update()
                step_ran_local = 1 if (ok_local == 1 and scaler.get_scale() >= prev_scale) else 0
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    sr_t = torch.tensor(step_ran_local, device=device, dtype=torch.int32)
                    dist.all_reduce(sr_t, op=dist.ReduceOp.MIN)
                    step_ran = bool(sr_t.item() > 0)
                else:
                    step_ran = bool(step_ran_local > 0)
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=2.0)
                ok_local = 1 if torch.isfinite(grad_norm) else 0
                if world_size > 1 and dist.is_available() and dist.is_initialized():
                    ok_t = torch.tensor(ok_local, device=device, dtype=torch.int32)
                    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                    ok_local = int(ok_t.item())
                if ok_local == 1:
                    optimizer.step()
                    step_ran = True
                else:
                    step_ran = False

            if step_ran:
                raw_model.retract_all_stiefel()

            if step_ran:
                global_step += 1
                prog_ema = min(1.0, global_step / float(max(1, total_steps)))
                tau_ema = 1.0 - (1.0 - 0.992) * 0.5 * (1.0 + math.cos(math.pi * prog_ema))
                tau_ema = min(tau_ema, 0.9995)
                with torch.no_grad():
                    for p_o, p_e in zip(raw_model.parameters(), ema_model.parameters()):
                        p_e.data.mul_(tau_ema).add_(p_o.data, alpha=1.0 - tau_ema)
                    ema_model.retract_all_stiefel()

            for k in ep_losses:
                ep_losses[k] += float(step_m[k].item())

        scheduler.step()
        for k in ep_losses:
            ep_losses[k] /= float(n_steps)

        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == epochs:
            if rank == 0:
                val_metrics = evaluate_stage1_distance_free(
                    raw_model, store, val_range=val_range, device=device
                )
                sel_score = val_metrics["prefix_r1"] + 0.10 * max(val_metrics["scale_pearson_lraw"], 0.0)
                save_s1_model = raw_model
                if bool(getattr(raw_model, "v3_mode", False)):
                    val_metrics_ema = evaluate_stage1_distance_free(
                        ema_model, store, val_range=val_range, device=device
                    )
                    sel_score_ema = val_metrics_ema["prefix_r1"] + 0.10 * max(
                        val_metrics_ema["scale_pearson_lraw"], 0.0
                    )
                    if sel_score_ema >= sel_score:
                        val_metrics = val_metrics_ema
                        sel_score = sel_score_ema
                        save_s1_model = ema_model
                improved = sel_score > best_score
                if improved:
                    best_score = sel_score
                    torch.save(
                        {
                            "epoch": ep + 1,
                            "model_state_dict": save_s1_model.state_dict(),
                            "normalizer": store.normalizer.to_dict(),
                            "val_metrics": val_metrics,
                            "embed_dim": save_s1_model.embed_dim,
                            "d_model": save_s1_model.d_model,
                            "d_set": save_s1_model.d_set,
                            "n_layers": int(len(save_s1_model.backbone.layers)),
                            "n_heads": int(save_s1_model.backbone.n_heads),
                            "d_ff": int(save_s1_model.backbone.layers[0].ffn.w_down.in_features),
                            "coord_only": save_s1_model.coord_only,
                            "v3_mode": bool(getattr(save_s1_model, "v3_mode", False)),
                            "use_stiefel_qr": bool(save_s1_model.head.use_stiefel_qr),
                            "use_gauss_lobatto": bool(save_s1_model.head.use_gauss_lobatto),
                            "zero_dyadic_blocks": bool(save_s1_model.head.zero_dyadic_blocks),
                            "zero_mass_blocks": bool(save_s1_model.head.zero_mass_blocks),
                            "posthoc_dense_ablation": bool(save_s1_model.head.posthoc_dense is not None),
                            "disable_measure_gates": bool(save_s1_model.disable_measure_gates),
                            "sphere_l2_ablation": bool(save_s1_model.sphere_l2_ablation),
                            "seed": seed,
                        },
                        best_ckpt_path,
                    )
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                dist.barrier()
            if rank == 0:
                rec = {
                    "epoch": ep + 1,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "time_s": round(time.time() - t_ep, 2),
                    **{f"loss_{k}": round(v, 5) for k, v in ep_losses.items()},
                    **{k: round(v, 5) for k, v in val_metrics.items()},
                    "best": improved,
                }
                history.append(rec)
                print(
                    f"[Stage1 ep {ep+1:03d}/{epochs}] loss={ep_losses['total']:.4f} "
                    f"(jepa={ep_losses['jepa']:.4f} scale={ep_losses['scale']:.4f} "
                    f"anti={ep_losses['anti']:.4f} cons={ep_losses['cons']:.4f}) "
                    f"| val_prefix_R@1={100*val_metrics['prefix_r1']:.2f}% "
                    f"r_Lraw={val_metrics['scale_pearson_lraw']:.3f} "
                    f"ortho={val_metrics['max_stiefel_ortho_err']:.2e} "
                    f"{'*BEST*' if improved else ''} ({time.time()-t_ep:.1f}s)",
                    flush=True,
                )

    if rank == 0:
        with open(out_dir / "stage1_history.json", "w") as f:
            json.dump(history, f, indent=2)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return best_ckpt_path
