"""
FlashAttention-2 / Fused-SDPA Spatio-Temporal Transformer + S_L-Equivariant Set-Attention
Backbone for TrajMIQ v2.6 (PVLDB Vol. 20).

Key architectural invariants:
  1. 100% Inductive in unified dataset-mean isotropic coordinates `p_iso` / `p_tilde`.
  2. Input MLPs (`kin_mlp`, `point_mlp`, `set_in_mlp`, `endpt_mlp`, `stats_mlp`)
     execute Linear + LayerNorm strictly in FP32 (`autocast(enabled=False)`).
  3. Hexagonal Multi-Scale 2D-RoPE (`d_head = 64`): M = 6 angles (theta_m = m*pi/6,
     D_12 12-fold rotational symmetry) x K_f = 4 frequencies = 24 spatial pairs (48 dims)
     + 4 arc-length pairs (8 dims) + 8 unrotated dims; exact identity RoPE (`cos=1, sin=0`)
     and zero coordinate Value skip on auxiliary tokens `[CLS], [ENDPT], [STATS]`.
  4. Parallel masked multi-scale `Conv1d(k=3, 5, bias=False)` stem + post-stem LayerNorm
     on `h_seq` ONLY, plus coordinate Value skip `v_j = W_v h_j + W_coord p_tilde_j`.
  5. Dedicated 2-layer Pre-LN `SetAttentionBranch` (`d_set = 128`) over 28-D strictly
     reversal-invariant per-vertex features with canonical lexicographic vertex ordering,
     guaranteeing exact bit-for-bit `h_set(T^rev)[L-1-i] == h_set(T)[i]` across FP32/TF32/AMP.
  6. In Stage-1 View-A (`je_mask is not None`), visible subsequence features are recomputed
     strictly from visible vertices `V` BEFORE stem & attention (zero hidden-neighbor leakage).
  7. `_pad_to_mult8` aligns all SDPA sequence lengths to multiples of 8 (`sm_61`/`sm_86` safe).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import (
    L_MAX_DEFAULT,
    POINT_AUX_DIM,
    POINT_KIN_DIM,
    R_CLIP_DEFAULT,
    SET_FOURIER_OCTAVES,
    SET_INPUT_DIM,
    TRAJ_SCALAR_DIM,
)
from .preprocess import recompute_subsequence_features_torch


def _pad_to_mult8(x: torch.Tensor, dim: int = 1, value: float = 0.0) -> Tuple[torch.Tensor, int]:
    """Pad tensor `x` along `dim` to a multiple of 8 for Cutlass FMHA alignment."""
    n = x.shape[dim]
    pad = (8 - (n % 8)) % 8
    if pad == 0:
        return x, 0
    ndim = x.ndim
    d = dim if dim >= 0 else ndim + dim
    # F.pad pads from last dim backwards: (left_last, right_last, ...)
    pad_spec = [0] * (2 * (ndim - d - 1)) + [0, pad]
    if x.dtype == torch.bool:
        return F.pad(x, pad_spec, value=bool(value)), pad
    return F.pad(x, pad_spec, value=value), pad


class NonWrappingDyadicFourier(nn.Module):
    """
    Deterministic non-wrapping dyadic Fourier encoding over [-R_clip, R_clip]^2:
      gamma(p) = [sin(2^k * pi * p / R_clip), cos(2^k * pi * p / R_clip)]_{k=0..n_octaves-1}
    Computed strictly in FP32 to prevent FP16 phase quantization.
    """

    def __init__(self, n_octaves: int = 8, r_clip: float = R_CLIP_DEFAULT):
        super().__init__()
        self.n_octaves = int(n_octaves)
        freqs = (2.0 ** torch.arange(n_octaves, dtype=torch.float32)) * (math.pi / float(r_clip))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, p_tilde: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            angles = p_tilde.float().unsqueeze(-1) * self.freqs.view(1, 1, 1, -1)
            emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
            return emb.flatten(start_dim=-2)


def _rotate_half_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to even/odd coordinate pairs along the last dimension."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(start_dim=-2)


class HexagonalMultiScale2DRoPE(nn.Module):
    """
    Hexagonal Multi-Scale 2D Spatial + Optional 1D Arc-Length Rotary Position Embedding.

    For canonical `d_head = 64` (32 pairs):
      - M = 6 hexagonal directions theta_m = m * pi / 6 (m = 0..5, D_12 symmetry)
      - K_f = 4 radial frequencies {pi/(2*R_clip), 3*pi/(2*R_clip), 5*pi/R_clip, 16*pi/R_clip}
      -> 24 spatial rotation pairs (48 dims)
      - If `include_arc=True`: 4 1D arc-length pairs (8 dims) + 4 unrotated pairs (8 dims)
      - If `include_arc=False`: 0 arc-length pairs + 8 unrotated pairs (16 dims)
    Adapts cleanly to smaller `d_head` divisible by 8 for compact unit tests.
    """

    def __init__(
        self,
        d_head: int = 64,
        r_clip: float = R_CLIP_DEFAULT,
        include_arc: bool = True,
    ):
        super().__init__()
        assert d_head % 8 == 0 and d_head >= 16, f"d_head ({d_head}) must be a multiple of 8 >= 16"
        self.d_head = int(d_head)
        self.r_clip = float(r_clip)
        self.include_arc = bool(include_arc)
        n_pairs = d_head // 2

        self.n_angles = 6
        if n_pairs >= 32:
            n_rad = 4
            n_arc = 4 if include_arc else 0
        elif n_pairs >= 16:
            n_rad = 2
            n_arc = 2 if include_arc else 0
        else:
            self.n_angles = 3
            n_rad = 2
            n_arc = 1 if include_arc else 0

        self.n_rad = n_rad
        self.n_spatial_pairs = self.n_angles * self.n_rad
        self.n_arc_pairs = n_arc
        self.n_unrot_pairs = n_pairs - self.n_spatial_pairs - self.n_arc_pairs
        assert self.n_unrot_pairs >= 0

        thetas = torch.arange(self.n_angles, dtype=torch.float32) * (math.pi / float(self.n_angles))
        dirs = torch.stack([torch.cos(thetas), torch.sin(thetas)], dim=0)  # (2, M)

        full_rad = torch.tensor([
            math.pi / (2.0 * self.r_clip),
            3.0 * math.pi / (2.0 * self.r_clip),
            5.0 * math.pi / self.r_clip,
            16.0 * math.pi / self.r_clip,
        ], dtype=torch.float32)
        if n_rad == 4:
            rad_freqs = full_rad
        else:
            rad_freqs = torch.tensor([full_rad[0], full_rad[-1]], dtype=torch.float32)

        # (2, M * K_f) wavevectors k_{m, r} = omega_r * u_m
        wavevecs = (dirs.unsqueeze(-1) * rad_freqs.view(1, 1, -1)).reshape(2, self.n_spatial_pairs)
        self.register_buffer("wavevecs", wavevecs, persistent=False)

        if self.n_arc_pairs > 0:
            freq_s = torch.logspace(
                math.log10(0.5 * math.pi),
                math.log10(16.0 * math.pi),
                steps=self.n_arc_pairs,
                dtype=torch.float32,
            )
        else:
            freq_s = torch.zeros(0, dtype=torch.float32)
        self.register_buffer("freq_s", freq_s, persistent=False)

    def build_cos_sin(
        self,
        pos_xy: torch.Tensor,
        pos_s: Optional[torch.Tensor] = None,
        n_aux: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        pos_xy: (B, S, 2), pos_s: optional (B, S) -> cos, sin of shape (B, 1, S, d_head // 2)
        First `n_aux` positions receive exact identity RoPE (`cos = 1, sin = 0`).
        """
        with torch.amp.autocast("cuda", enabled=False):
            B, S, _ = pos_xy.shape
            ang_sp = pos_xy.float() @ self.wavevecs  # (B, S, n_spatial_pairs)
            parts = [ang_sp]
            if self.n_arc_pairs > 0:
                assert pos_s is not None, "pos_s required when include_arc=True"
                ang_s = pos_s.float().unsqueeze(-1) * self.freq_s.view(1, 1, -1)
                parts.append(ang_s)
            if self.n_unrot_pairs > 0:
                parts.append(torch.zeros((B, S, self.n_unrot_pairs), dtype=torch.float32, device=pos_xy.device))
            angles = torch.cat(parts, dim=-1)  # (B, S, d_head // 2)
            if n_aux > 0:
                angles = angles.clone()
                angles[:, :n_aux, :] = 0.0
            angles = angles.unsqueeze(1)
            return torch.cos(angles), torch.sin(angles)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c = cos.to(dtype=q.dtype)
        s = sin.to(dtype=q.dtype)
        return _rotate_half_pairs(q, c, s), _rotate_half_pairs(k, c, s)


# Backwards-compatible alias
Axial2DSpatialArcRoPE = HexagonalMultiScale2DRoPE


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 768, dropout: float = 0.05):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, disable_dropout: bool = False) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        act = F.silu(gate) * up
        return self.w_down(act if disable_dropout else self.drop(act))


def _build_rel_geo_interp(
    pos_xy: torch.Tensor,
    pos_s: Optional[torch.Tensor],
    valid_tokens: torch.Tensor,
    n_aux: int,
    r_clip: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Precompute Lipschitz-continuous piecewise-linear soft-binning indices & weights for
    OARA-style pairwise spatial distance (32 log-spaced bins) and arc-length gap (16 bins).
    Strictly symmetric in `(i, j)`, zero on auxiliary (`< n_aux`) and invalid tokens, and
    exempt from discrete bin-edge jumps under 1-ULP path-reversal rounding.
    """
    with torch.amp.autocast("cuda", enabled=False):
        B, S, _ = pos_xy.shape
        pt_valid = valid_tokens.clone()
        if n_aux > 0 and S > 0:
            pt_valid[:, : min(n_aux, S)] = False
        pair_pt_mask = pt_valid.unsqueeze(2) & pt_valid.unsqueeze(1)  # (B, S, S)

        diff_xy = pos_xy.float().unsqueeze(2) - pos_xy.float().unsqueeze(1)  # (B, S, S, 2)
        dist_ij = torch.linalg.vector_norm(diff_xy, dim=-1)                  # (B, S, S)
        denom_log = math.log1p(4.0 * max(float(r_clip), 1.0) / 0.015)
        u_d = 31.0 * (torch.log1p(dist_ij / 0.015) / denom_log).clamp(0.0, 1.0)
        d_lo_f = u_d.floor().clamp(0.0, 30.0)
        d_lo = d_lo_f.to(torch.uint8)
        d_w = (u_d - d_lo_f).clamp(0.0, 1.0)

        if pos_s is not None:
            ds_ij = (pos_s.float().unsqueeze(2) - pos_s.float().unsqueeze(1)).abs()
            u_a = (15.0 * ds_ij.clamp(0.0, 1.0)).clamp(0.0, 15.0)
            a_lo_f = u_a.floor().clamp(0.0, 14.0)
            a_lo: Optional[torch.Tensor] = a_lo_f.to(torch.uint8)
            a_w: Optional[torch.Tensor] = (u_a - a_lo_f).clamp(0.0, 1.0)
        else:
            a_lo, a_w = None, None
        return pair_pt_mask, d_lo, d_w, a_lo, a_w


class _SoftBinPiecewiseLinearFn(torch.autograd.Function):
    """
    Zero-atomic piecewise-linear soft-binning lookup for OARA pairwise spatial & arc biases.
    Forward evaluates `((1 - w) * table[lo] + w * table[lo + 1]) * pair_mask` directly in FP32
    with zero auxiliary buffer allocation; backward partitions valid pairs into row-disjoint
    chunks (`<= 65536` rows) of `scatter_` + cuBLAS `addmm_`, emitting zero global float
    `atomicAdd` instructions (eliminating catastrophic L2 atomic contention on Pascal `sm_61`
    while matching exact FP32 indexing autograd to `< 1e-6`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        t_d: torch.Tensor,
        d_lo: torch.Tensor,
        d_w: torch.Tensor,
        pair_pt_mask: torch.Tensor,
        t_a: Optional[torch.Tensor] = None,
        a_lo: Optional[torch.Tensor] = None,
        a_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d_idx = d_lo.long()
        b_ij = (1.0 - d_w).unsqueeze(-1) * t_d[d_idx] + d_w.unsqueeze(-1) * t_d[d_idx + 1]
        has_arc = (t_a is not None) and (a_lo is not None) and (a_w is not None)
        if has_arc:
            assert t_a is not None and a_lo is not None and a_w is not None
            a_idx = a_lo.long()
            b_ij = b_ij + (1.0 - a_w).unsqueeze(-1) * t_a[a_idx] + a_w.unsqueeze(-1) * t_a[a_idx + 1]
            ctx.save_for_backward(
                d_lo if d_lo.dtype == torch.uint8 else d_lo.to(torch.uint8),
                d_w,
                pair_pt_mask,
                a_lo if a_lo.dtype == torch.uint8 else a_lo.to(torch.uint8),
                a_w,
            )
            ctx.n_arc_bins = int(t_a.shape[0])
        else:
            ctx.save_for_backward(
                d_lo if d_lo.dtype == torch.uint8 else d_lo.to(torch.uint8),
                d_w,
                pair_pt_mask,
            )
            ctx.n_arc_bins = 0
        ctx.has_arc = has_arc
        ctx.n_dist_bins = int(t_d.shape[0])
        ctx.n_heads = int(t_d.shape[1])
        return b_ij * pair_pt_mask.unsqueeze(-1).float()

    @staticmethod
    def _accum_table_grad(
        g_valid: torch.Tensor,
        lo_valid: torch.Tensor,
        w_valid: torch.Tensor,
        n_bins: int,
        n_heads: int,
    ) -> torch.Tensor:
        grad_table = g_valid.new_zeros((n_bins, n_heads))
        n_val = int(g_valid.shape[0])
        if n_val == 0:
            return grad_table
        chunk = 65536
        buf = g_valid.new_empty((min(n_val, chunk), n_bins))
        for start in range(0, n_val, chunk):
            end = min(start + chunk, n_val)
            b_slice = buf[: end - start]
            g_c = g_valid[start:end]
            lo_c = lo_valid[start:end].unsqueeze(1)
            w_c = w_valid[start:end].unsqueeze(1)
            b_slice.zero_()
            b_slice.scatter_(1, lo_c, 1.0 - w_c)
            b_slice.scatter_(1, lo_c + 1, w_c)
            grad_table.addmm_(b_slice.t(), g_c)
        return grad_table

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        d_lo_u8, d_w, pair_pt_mask = saved[0], saved[1], saved[2]
        H = ctx.n_heads
        need_d = bool(ctx.needs_input_grad[0])
        need_a = bool(ctx.has_arc and ctx.needs_input_grad[4])
        if not (need_d or need_a):
            return None, None, None, None, None, None, None

        g_flat = grad_out.contiguous().float().view(-1, H)
        valid_idx = pair_pt_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        has_valid = int(valid_idx.numel()) > 0
        g_val = g_flat.index_select(0, valid_idx) if has_valid else g_flat[:0]

        grad_t_d: Optional[torch.Tensor] = None
        if need_d:
            if not has_valid:
                grad_t_d = g_flat.new_zeros((ctx.n_dist_bins, H))
            else:
                d_lo_val = d_lo_u8.reshape(-1).index_select(0, valid_idx).long()
                d_w_val = d_w.reshape(-1).index_select(0, valid_idx).float()
                grad_t_d = _SoftBinPiecewiseLinearFn._accum_table_grad(
                    g_val, d_lo_val, d_w_val, ctx.n_dist_bins, H
                )

        grad_t_a: Optional[torch.Tensor] = None
        if need_a:
            a_lo_u8, a_w = saved[3], saved[4]
            if not has_valid:
                grad_t_a = g_flat.new_zeros((ctx.n_arc_bins, H))
            else:
                a_lo_val = a_lo_u8.reshape(-1).index_select(0, valid_idx).long()
                a_w_val = a_w.reshape(-1).index_select(0, valid_idx).float()
                grad_t_a = _SoftBinPiecewiseLinearFn._accum_table_grad(
                    g_val, a_lo_val, a_w_val, ctx.n_arc_bins, H
                )

        return grad_t_d, None, None, None, grad_t_a, None, None


class FlashRoPETransformerLayer(nn.Module):
    """
    Pre-LN Transformer layer with Hexagonal 2D+1D RoPE, Coordinate Value Skip,
    and (in `v3_mode`) zero-initialized OARA pairwise spatial + arc attention bias:
      v_j = W_v h_j + W_coord p_tilde_j   (zero on [CLS]/[ENDPT]/[STATS] and padding).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 768,
        dropout: float = 0.05,
        use_coord_v_skip: bool = True,
        use_rel_geo_bias: bool = False,
        include_arc_bias: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = float(dropout)
        self.use_rel_geo_bias = bool(use_rel_geo_bias)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_coord_v = nn.Linear(2, d_model, bias=False) if use_coord_v_skip else None
        if self.w_coord_v is not None:
            nn.init.normal_(self.w_coord_v.weight, mean=0.0, std=0.02)
        if self.use_rel_geo_bias:
            self.dist_bias_table = nn.Parameter(torch.zeros(n_heads, 32, dtype=torch.float32))
            self.arc_bias_table = (
                nn.Parameter(torch.zeros(n_heads, 16, dtype=torch.float32))
                if include_arc_bias
                else None
            )
        else:
            self.dist_bias_table = None
            self.arc_bias_table = None
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: HexagonalMultiScale2DRoPE,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_key_mask: Optional[torch.Tensor],
        coord_v_skip: Optional[torch.Tensor] = None,
        disable_dropout: bool = False,
        rel_geo_interp: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, S, d_head)
        k = qkv[:, :, 1].transpose(1, 2)
        v_raw = qkv[:, :, 2]              # (B, S, H, d_head)
        if self.w_coord_v is not None and coord_v_skip is not None:
            c_add = self.w_coord_v(coord_v_skip.to(dtype=h.dtype)).view(B, S, self.n_heads, self.d_head)
            v_raw = v_raw + c_add
        v = v_raw.transpose(1, 2)

        q, k = rope(q, k, cos, sin)

        eff_attn_mask = sdpa_key_mask
        if self.dist_bias_table is not None and rel_geo_interp is not None:
            pair_pt_mask, d_lo, d_w, a_lo, a_w = rel_geo_interp
            with torch.amp.autocast("cuda", enabled=False):
                t_d = self.dist_bias_table.float().t()  # (32, H)
                t_a = (
                    self.arc_bias_table.float().t()
                    if (self.arc_bias_table is not None and a_lo is not None and a_w is not None)
                    else None
                )
                b_ij = _SoftBinPiecewiseLinearFn.apply(t_d, d_lo, d_w, pair_pt_mask, t_a, a_lo, a_w)
                bias_4d = b_ij.permute(0, 3, 1, 2).contiguous()  # (B, H, S, S)
                if sdpa_key_mask is not None:
                    bias_4d = bias_4d.masked_fill(~sdpa_key_mask, float("-inf"))
            eff_attn_mask = bias_4d.to(dtype=q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=eff_attn_mask,
            dropout_p=0.0 if disable_dropout else (self.dropout if self.training else 0.0),
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.proj(attn_out)
        x = x + self.ffn(self.norm2(x), disable_dropout=disable_dropout)
        return x


class SetAttentionBranch(nn.Module):
    """
    2-Layer S_L-Equivariant Pre-LN Set-Attention Module (`d_set = 128`).

    Takes 28-D reversal-invariant vertex inputs:
      [asinh(p_iso / R_clip) (2), NonWrappingDyadicFourier(p_tilde, 6) (24), m_frac (1), kappa_loc (1)]
    Canonically sorts valid vertices lexicographically by `(p_iso_x, p_iso_y, m_frac, kappa_loc)`
    before self-attention and scatters back afterward so `h_set` is BIT-FOR-BIT
    equivariant to vertex permutation & orientation reversal across FP32, TF32, BF16, and FP16.
    """

    def __init__(
        self,
        d_set: int = 128,
        n_layers: int = 2,
        n_heads: int = 2,
        d_ff: int = 384,
        dropout: float = 0.0,
        r_clip: float = R_CLIP_DEFAULT,
        use_rel_geo_bias: bool = False,
    ):
        super().__init__()
        self.d_set = int(d_set)
        self.r_clip = float(r_clip)
        self.use_rel_geo_bias = bool(use_rel_geo_bias)
        self.fourier6 = NonWrappingDyadicFourier(n_octaves=SET_FOURIER_OCTAVES, r_clip=r_clip)
        self.in_mlp = nn.Sequential(
            nn.Linear(SET_INPUT_DIM, d_set),
            nn.LayerNorm(d_set),
            nn.GELU(),
            nn.Linear(d_set, d_set),
            nn.LayerNorm(d_set),
        )
        self.rope2d = HexagonalMultiScale2DRoPE(
            d_head=d_set // n_heads, r_clip=r_clip, include_arc=False
        )
        self.layers = nn.ModuleList([
            FlashRoPETransformerLayer(
                d_model=d_set,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_coord_v_skip=True,
                use_rel_geo_bias=use_rel_geo_bias,
                include_arc_bias=False,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_set)

    @staticmethod
    def _canonical_perm(
        p_iso: torch.Tensor,
        m_frac: torch.Tensor,
        kappa: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute deterministic lexicographic permutation sorting valid tokens by
        `(p_iso_x, p_iso_y, m_frac, kappa)` and placing invalid tokens at the end.
        """
        B, L, _ = p_iso.shape
        if L <= 1:
            idx = torch.arange(L, device=p_iso.device, dtype=torch.long).unsqueeze(0).expand(B, L)
            return idx, idx
        # Sequential stable radix-like sort from least-significant to most-significant key
        keys = [
            kappa.squeeze(-1).float(),
            m_frac.squeeze(-1).float(),
            p_iso[..., 1].float(),
            p_iso[..., 0].float(),
            (~valid_mask).float(),
        ]
        perm = torch.arange(L, device=p_iso.device, dtype=torch.long).unsqueeze(0).expand(B, L)
        for key in keys:
            k_ord = torch.gather(key, 1, perm)
            step = torch.argsort(k_ord, dim=1, stable=True)
            perm = torch.gather(perm, 1, step)
        inv_perm = torch.argsort(perm, dim=1)
        return perm, inv_perm

    def forward(
        self,
        p_iso: torch.Tensor,      # (B, L, 2)
        p_tilde: torch.Tensor,    # (B, L, 2)
        m_frac: torch.Tensor,     # (B, L, 1)
        kappa_loc: torch.Tensor,  # (B, L, 1)
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> torch.Tensor:
        B, L, _ = p_iso.shape
        if L == 0:
            return torch.zeros((B, 0, self.d_set), device=p_iso.device, dtype=torch.float32)

        # Ensure every row has at least 1 valid key so SDPA never produces all-masked NaNs
        empty_rows = ~valid_mask.any(dim=1)
        safe_valid = valid_mask.clone() if bool(empty_rows.any()) else valid_mask
        if bool(empty_rows.any()):
            safe_valid[empty_rows, 0] = True

        with torch.amp.autocast("cuda", enabled=False):
            p_asinh = torch.asinh(p_iso.float() / max(self.r_clip, 1e-6))
            four24 = self.fourier6(p_tilde)
            raw_28 = torch.cat([
                p_asinh,
                four24,
                m_frac.float(),
                kappa_loc.float(),
            ], dim=-1) * valid_mask.unsqueeze(-1).float()
            x0 = self.in_mlp(raw_28)  # (B, L, d_set) FP32

        work_dtype = p_tilde.dtype if p_tilde.is_floating_point() else torch.float32
        if torch.is_autocast_enabled():
            work_dtype = torch.get_autocast_gpu_dtype()
        x = x0.to(dtype=work_dtype)

        perm, inv_perm = self._canonical_perm(p_iso, m_frac, kappa_loc, safe_valid)
        perm_d = perm.unsqueeze(-1).expand(B, L, self.d_set)
        perm_2 = perm.unsqueeze(-1).expand(B, L, 2)

        x_s = torch.gather(x, 1, perm_d)
        pt_s = torch.gather(p_tilde, 1, perm_2)
        val_s = torch.gather(safe_valid, 1, perm)
        pt_v = pt_s * val_s.unsqueeze(-1).to(pt_s.dtype)

        x_pad, pad_r = _pad_to_mult8(x_s, dim=1, value=0.0)
        pt_pad, _ = _pad_to_mult8(pt_s, dim=1, value=0.0)
        pt_v_pad, _ = _pad_to_mult8(pt_v, dim=1, value=0.0)
        val_pad, _ = _pad_to_mult8(val_s, dim=1, value=0.0)

        cos, sin = self.rope2d.build_cos_sin(pt_pad, pos_s=None, n_aux=0)
        key_mask = val_pad.view(B, 1, 1, L + pad_r)
        rel_geo = (
            _build_rel_geo_interp(pt_pad, pos_s=None, valid_tokens=val_pad.bool(), n_aux=0, r_clip=self.r_clip)
            if self.use_rel_geo_bias
            else None
        )

        h = x_pad
        for layer in self.layers:
            h = layer(h, self.rope2d, cos, sin, key_mask, coord_v_skip=pt_v_pad, rel_geo_interp=rel_geo)
        h = self.final_norm(h[:, :L, :])

        inv_d = inv_perm.unsqueeze(-1).expand(B, L, self.d_set)
        h_unsorted = torch.gather(h, 1, inv_d)
        return h_unsorted * valid_mask.unsqueeze(-1).to(h_unsorted.dtype)


class TrajMIQBackbone(nn.Module):
    """
    Inductive Spatio-Temporal Backbone producing:
      - h_seq   : (B, L, d_model) contextual sequential point embeddings
      - h_set   : (B, L, d_set)   S_L-equivariant spatial point embeddings
      - h_cls   : (B, d_model)    global [CLS] auxiliary token
      - h_endpt : (B, d_model)    endpoint auxiliary token
      - h_stats : (B, d_model)    scale/statistics auxiliary token
    """

    def __init__(
        self,
        d_model: int = 256,
        d_set: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 768,
        n_set_layers: int = 2,
        n_set_heads: int = 2,
        dropout: float = 0.05,
        r_clip: float = R_CLIP_DEFAULT,
        l0_scale: float = 50.0,
        l_arc0_scale: float = 1.0,
        t0_scale: float = 300.0,
        v0_scale: float = 0.01,
        erp_gap_iso: Optional[Tuple[float, float]] = None,
        coord_only: bool = True,
        v3_mode: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_set = int(d_set)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.r_clip = float(r_clip)
        self.l0_scale = float(l0_scale)
        self.l_arc0_scale = float(l_arc0_scale)
        self.t0_scale = float(t0_scale)
        self.v0_scale = float(v0_scale)
        self.coord_only = bool(coord_only)
        self.v3_mode = bool(v3_mode)
        g_init = torch.zeros(2, dtype=torch.float32) if erp_gap_iso is None else torch.tensor(erp_gap_iso, dtype=torch.float32)
        self.register_buffer("erp_gap_iso_buf", g_init, persistent=False)

        self.fourier8 = NonWrappingDyadicFourier(n_octaves=8, r_clip=r_clip)

        # Input MLPs (all executed strictly in FP32 in forward!)
        self.kin_mlp = nn.Sequential(
            nn.Linear(POINT_KIN_DIM, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        # 2 (asinh p_iso) + 32 (Fourier8) + 9 (ch3) + 32 (kin_emb) = 75 dims
        self.point_in_dim = 2 + 32 + POINT_AUX_DIM + 32
        self.point_mlp = nn.Sequential(
            nn.Linear(self.point_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Parallel masked multi-scale Conv1d stem on h_seq ONLY (bias=False!)
        conv_groups = 4 if d_model % 4 == 0 else 1
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=conv_groups, bias=False)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=conv_groups, bias=False)
        self.post_stem_norm = nn.LayerNorm(d_model)

        # Dedicated 2-layer S_L-equivariant Set-Attention branch
        self.set_branch = SetAttentionBranch(
            d_set=d_set,
            n_layers=n_set_layers,
            n_heads=n_set_heads,
            d_ff=3 * d_set,
            dropout=dropout,
            r_clip=r_clip,
            use_rel_geo_bias=self.v3_mode,
        )

        # 3 Auxiliary Global Tokens: [CLS], [ENDPT], [STATS]
        self.cls_bias = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_bias, std=0.02)
        self.endpt_mlp = nn.Sequential(
            nn.Linear(8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.stats_mlp = nn.Sequential(
            nn.Linear(TRAJ_SCALAR_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.rope = HexagonalMultiScale2DRoPE(
            d_head=d_model // n_heads, r_clip=r_clip, include_arc=True
        )
        self.layers = nn.ModuleList([
            FlashRoPETransformerLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                use_coord_v_skip=True,
                use_rel_geo_bias=self.v3_mode,
                include_arc_bias=True,
            )
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def _forward_unmasked(
        self,
        p_iso: torch.Tensor,     # (B, L, 2)
        p_tilde: torch.Tensor,   # (B, L, 2)
        ch3: torch.Tensor,       # (B, L, 9)
        kin: torch.Tensor,       # (B, L, 5)
        scalars: torch.Tensor,   # (B, 24)
        mask: torch.Tensor,      # (B, L) bool
    ) -> Dict[str, torch.Tensor]:
        B, L, _ = p_tilde.shape
        valid_f_fp32 = mask.unsqueeze(-1).float()

        # Input MLPs run strictly in FP32 to prevent FP16 overflow on outliers / sm_61
        with torch.amp.autocast("cuda", enabled=False):
            p_asinh = torch.asinh(p_iso.float() / max(self.r_clip, 1e-6))
            four32 = self.fourier8(p_tilde)
            kin_emb = self.kin_mlp(kin.float())
            raw_pt = torch.cat([p_asinh, four32, ch3.float(), kin_emb], dim=-1) * valid_f_fp32
            x_pts_fp32 = self.point_mlp(raw_pt) * valid_f_fp32

            sc_f = scalars.float()
            endpt_in = torch.cat([
                sc_f[:, 13:17],  # start_asinh (2), end_asinh (2)
                sc_f[:, 4:6],    # log1p(L_raw), log1p(L_arc)
                sc_f[:, 17:19],  # chord_len, tortuosity
            ], dim=-1)
            endpt_tok_fp32 = self.endpt_mlp(endpt_in).unsqueeze(1)
            stats_tok_fp32 = self.stats_mlp(sc_f).unsqueeze(1)

        work_dtype = x_pts_fp32.dtype
        if torch.is_autocast_enabled():
            work_dtype = torch.get_autocast_gpu_dtype()

        x_pts = x_pts_fp32.to(dtype=work_dtype)
        valid_f = mask.unsqueeze(-1).to(dtype=work_dtype)

        # Parallel masked multi-scale Conv1d stem on h_seq ONLY
        if L > 0:
            x_perm = (x_pts * valid_f).transpose(1, 2)  # (B, D, L)
            c_out = 0.5 * (self.conv3(x_perm) + self.conv5(x_perm)).transpose(1, 2)
            x_pts = self.post_stem_norm(x_pts + c_out * valid_f) * valid_f

        # S_L-equivariant Set-Attention branch
        h_set = self.set_branch(
            p_iso=p_iso,
            p_tilde=p_tilde,
            m_frac=ch3[..., 2:3],
            kappa_loc=ch3[..., 3:4],
            valid_mask=mask,
        )

        # Auxiliary global tokens [CLS], [ENDPT], [STATS]
        vis_cnt = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_tok = (x_pts * valid_f).sum(dim=1, keepdim=True) / vis_cnt
        cls_tok = mean_tok + self.cls_bias.to(dtype=work_dtype)
        endpt_tok = endpt_tok_fp32.to(dtype=work_dtype)
        stats_tok = stats_tok_fp32.to(dtype=work_dtype)

        tokens = torch.cat([cls_tok, endpt_tok, stats_tok, x_pts], dim=1)  # (B, 3+L, D)

        zeros_aux_xy = torch.zeros((B, 3, 2), device=p_tilde.device, dtype=p_tilde.dtype)
        pos_xy = torch.cat([zeros_aux_xy, p_tilde], dim=1)
        coord_v_skip = torch.cat([zeros_aux_xy, p_tilde * mask.unsqueeze(-1).to(p_tilde.dtype)], dim=1)

        zeros_aux_s = torch.zeros((B, 3), device=p_tilde.device, dtype=torch.float32)
        pos_s = torch.cat([zeros_aux_s, ch3[..., 0].float()], dim=1)

        aux_valid = torch.ones((B, 3), device=mask.device, dtype=torch.bool)
        full_valid = torch.cat([aux_valid, mask], dim=1)

        tokens_pad, pad_r = _pad_to_mult8(tokens, dim=1, value=0.0)
        pos_xy_pad, _ = _pad_to_mult8(pos_xy, dim=1, value=0.0)
        pos_s_pad, _ = _pad_to_mult8(pos_s, dim=1, value=0.0)
        coord_v_pad, _ = _pad_to_mult8(coord_v_skip, dim=1, value=0.0)
        full_valid_pad, _ = _pad_to_mult8(full_valid, dim=1, value=0.0)

        # Exact identity RoPE (cos=1, sin=0) on the 3 auxiliary tokens (n_aux=3)
        cos, sin = self.rope.build_cos_sin(pos_xy_pad, pos_s_pad, n_aux=3)
        sdpa_key_mask = full_valid_pad.view(B, 1, 1, 3 + L + pad_r)
        rel_geo = (
            _build_rel_geo_interp(pos_xy_pad, pos_s_pad, valid_tokens=full_valid_pad.bool(), n_aux=3, r_clip=self.r_clip)
            if self.v3_mode
            else None
        )

        h = tokens_pad
        for layer in self.layers:
            h = layer(h, self.rope, cos, sin, sdpa_key_mask, coord_v_skip=coord_v_pad, rel_geo_interp=rel_geo)
        h = self.final_norm(h)

        h_seq = (h[:, 3:3 + L, :] * valid_f).float()
        return {
            "h_cls": h[:, 0, :].float(),
            "h_endpt": h[:, 1, :].float(),
            "h_stats": h[:, 2, :].float(),
            "h_seq": h_seq,
            "h_set": h_set.float(),
            "p_iso": p_iso.float(),
            "p_tilde": p_tilde.float(),
            "p_rope": p_tilde.float(),
            "vis_mask": mask,
        }

    def _build_reversed_seq_inputs_gpu(
        self,
        p_iso: torch.Tensor,     # (B, L, 2)
        p_tilde: torch.Tensor,   # (B, L, 2)
        ch3: torch.Tensor,       # (B, L, 9)
        kin: torch.Tensor,       # (B, L, 5)
        scalars: torch.Tensor,   # (B, 24)
        mask: torch.Tensor,      # (B, L) bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Construct exact path-reversed sequential tensors `(p_iso_rev, p_tilde_rev, ch3_rev,
        kin_rev, scalars_rev, rev_idx)` on device matching `_build_compacted_features_np(T[::-1])`
        across all edge cases (`L_b == 1`, zero-arc `L_b >= 2`, `L_raw > max_len`, CoordOnly & Full).
        """
        B, L, _ = p_tilde.shape
        device = p_tilde.device
        lengths = mask.sum(dim=1)  # (B,)
        idx_grid = torch.arange(L, device=device).unsqueeze(0).expand(B, L)  # (B, L)
        rev_idx = torch.where(mask, (lengths.unsqueeze(1) - 1 - idx_grid).clamp(min=0), idx_grid)
        valid_f = mask.float()

        idx_2 = rev_idx.unsqueeze(-1).expand(B, L, 2)
        p_iso_rev = torch.gather(p_iso.float(), 1, idx_2) * valid_f.unsqueeze(-1)
        p_tilde_rev = torch.gather(p_tilde.float(), 1, idx_2) * valid_f.unsqueeze(-1)

        idx_9 = rev_idx.unsqueeze(-1).expand(B, L, ch3.shape[-1])
        ch3_flip = torch.gather(ch3.float(), 1, idx_9) * valid_f.unsqueeze(-1)

        # Exact float64 symmetric arc-length s_bar_rev & sequential tangents/turning angles on p_iso_rev
        p64 = p_iso_rev.to(torch.float64)
        s_bar_rev = torch.zeros((B, L), device=device, dtype=torch.float32)
        cos_th = torch.ones((B, L), device=device, dtype=torch.float32) * valid_f
        sin_th = torch.zeros((B, L), device=device, dtype=torch.float32)
        cos_dth = torch.ones((B, L), device=device, dtype=torch.float32) * valid_f
        sin_dth = torch.zeros((B, L), device=device, dtype=torch.float32)

        if L >= 2:
            e_idx = idx_grid[:, :-1]  # 0 .. L-2
            edge_valid = e_idx < (lengths - 1).unsqueeze(1)  # (B, L-1)
            dp_edges = (p64[:, 1:] - p64[:, :-1]) * edge_valid.unsqueeze(-1).to(torch.float64)
            ds = torch.hypot(dp_edges[..., 0], dp_edges[..., 1])  # (B, L-1)
            cum_fwd = torch.zeros((B, L), device=device, dtype=torch.float64)
            cum_fwd[:, 1:] = torch.cumsum(ds, dim=1)
            edge_rev_idx = torch.where(
                edge_valid,
                (lengths.unsqueeze(1) - 2 - e_idx).clamp(min=0, max=L - 2),
                e_idx,
            )
            ds_bwd = torch.gather(ds, 1, edge_rev_idx) * edge_valid.to(torch.float64)
            cum_bwd_rev = torch.zeros((B, L), device=device, dtype=torch.float64)
            cum_bwd_rev[:, 1:] = torch.cumsum(ds_bwd, dim=1)
            cum_bwd = torch.gather(cum_bwd_rev, 1, rev_idx) * valid_f.to(torch.float64)
            l_arc = 0.5 * (torch.gather(cum_fwd, 1, (lengths - 1).clamp(min=0).unsqueeze(1)).squeeze(1) + cum_bwd[:, 0])  # (B,)

            has_len2 = lengths >= 2
            pos_arc = has_len2 & (l_arc > 1e-8)
            # Symmetric forward/backward cumulative arc-length matching _symmetric_arclength_and_curvature_np
            s_pos = (0.5 * (cum_fwd + (l_arc.unsqueeze(1) - cum_bwd).clamp(min=0.0)) / l_arc.clamp(min=1e-8).unsqueeze(1)).clamp(0.0, 1.0).to(torch.float32)
            s_lin = (idx_grid.to(torch.float32) / (lengths - 1).clamp(min=1).to(torch.float32).unsqueeze(1)).clamp(0.0, 1.0)
            s_cand = torch.where(pos_arc.unsqueeze(1), s_pos, torch.where(has_len2.unsqueeze(1), s_lin, s_bar_rev))
            # Pin exact endpoint s_bar_rev[0]=0 and s_bar_rev[L_b-1]=1 for L_b >= 2
            s_cand[:, 0] = 0.0
            last_col = (lengths - 1).clamp(min=0).unsqueeze(1)
            end_val = torch.where(has_len2.unsqueeze(1), torch.ones((B, 1), device=device, dtype=torch.float32), torch.zeros((B, 1), device=device, dtype=torch.float32))
            s_cand.scatter_(1, last_col, end_val)
            s_bar_rev = s_cand * valid_f

            dp = torch.zeros((B, L, 2), device=device, dtype=torch.float64)
            dp[:, 1:] = dp_edges
            dp[:, 0] = dp_edges[:, 0]
            step_len = torch.hypot(dp[..., 0], dp[..., 1])
            denom = step_len.clamp(min=1e-8)
            zero_step = step_len <= 1e-8
            cth = torch.where(zero_step, torch.ones_like(denom), dp[..., 0] / denom)
            sth = torch.where(zero_step, torch.zeros_like(denom), dp[..., 1] / denom)
            cth_f = cth.to(torch.float32)
            sth_f = sth.to(torch.float32)
            cos_th = torch.where(has_len2.unsqueeze(1), cth_f, torch.ones_like(cth_f)) * valid_f
            sin_th = torch.where(has_len2.unsqueeze(1), sth_f, torch.zeros_like(sth_f)) * valid_f

            cd = torch.ones((B, L), device=device, dtype=torch.float32)
            sd = torch.zeros((B, L), device=device, dtype=torch.float32)
            cd[:, 1:] = torch.clamp(cth[:, 1:] * cth[:, :-1] + sth[:, 1:] * sth[:, :-1], -1.0, 1.0).to(torch.float32)
            sd[:, 1:] = torch.clamp(cth[:, :-1] * sth[:, 1:] - sth[:, :-1] * cth[:, 1:], -1.0, 1.0).to(torch.float32)
            cos_dth = torch.where(has_len2.unsqueeze(1), cd, torch.ones_like(cd)) * valid_f
            sin_dth = torch.where(has_len2.unsqueeze(1), sd, torch.zeros_like(sd)) * valid_f

        # Cumulative multiplicity reversal via exact integer recovery in float64
        l_raw_cand = torch.round(torch.expm1(scalars[:, 4].to(torch.float64))).clamp(min=1.0).unsqueeze(1)
        scaled_cm = ch3[..., 4].to(torch.float64) * l_raw_cand
        rounded_cm = torch.round(scaled_cm)
        is_exact_int = ((scaled_cm - rounded_cm).abs() * valid_f.to(torch.float64)).amax(dim=1, keepdim=True) < 1e-3
        cm64 = torch.where(is_exact_int, rounded_cm, ch3[..., 4].to(torch.float64)) * valid_f.to(torch.float64)
        mult64 = torch.zeros_like(cm64)
        mult64[:, 0] = cm64[:, 0]
        if L >= 2:
            mult64[:, 1:] = (cm64[:, 1:] - cm64[:, :-1]).clamp(min=0.0) * mask[:, 1:].to(torch.float64)
        mult_rev = torch.gather(mult64, 1, rev_idx) * valid_f.to(torch.float64)
        tot_mult = mult_rev.sum(dim=1, keepdim=True).clamp(min=1e-12)
        cum_m_rev = (torch.cumsum(mult_rev, dim=1) / tot_mult).clamp(0.0, 1.0).to(torch.float32) * valid_f

        # Optional Full-kinematics channels [5..8] and accel_dt
        if self.coord_only:
            t_norm_rev = torch.zeros_like(s_bar_rev)
            log_tdur_rev = torch.zeros_like(s_bar_rev)
            dt_speed_rev = torch.zeros_like(s_bar_rev)
            erp_pt_rev = torch.zeros_like(s_bar_rev)
            accel_rev = torch.zeros_like(s_bar_rev)
        else:
            has_tdur = (scalars[:, 19] > 0.0) & (lengths >= 2)
            t_norm_rev = torch.where(
                has_tdur.unsqueeze(1),
                (1.0 - ch3_flip[..., 5]).clamp(0.0, 1.0),
                torch.zeros_like(s_bar_rev),
            ) * valid_f
            log_tdur_rev = ch3_flip[..., 6] * valid_f
            erp_pt_rev = ch3_flip[..., 8] * valid_f
            dt_speed_rev = torch.zeros_like(s_bar_rev)
            accel_rev = torch.zeros_like(s_bar_rev)
            if L >= 2:
                # Reversed edge i (1 <= i <= L_b - 1) has the exact speed of forward edge (L_b - i)
                edge_src = (lengths.unsqueeze(1) - idx_grid).clamp(0, L - 1)
                spd_rev = torch.gather(ch3[..., 7].float(), 1, edge_src) * valid_f
                spd_rev[:, 0] = spd_rev[:, 1]
                has_l2_f = (lengths >= 2).unsqueeze(1).float()
                dt_speed_rev = spd_rev * has_l2_f * valid_f
                v_ratio = torch.sinh(dt_speed_rev.to(torch.float64))
                dv_ratio = torch.zeros_like(v_ratio)
                dv_ratio[:, 1:] = v_ratio[:, 1:] - v_ratio[:, :-1]
                accel_rev = torch.asinh(dv_ratio).to(torch.float32) * has_l2_f * valid_f

        ch3_rev = torch.stack([
            s_bar_rev,
            ch3_flip[..., 1],
            ch3_flip[..., 2],
            ch3_flip[..., 3],
            cum_m_rev,
            t_norm_rev,
            log_tdur_rev,
            dt_speed_rev,
            erp_pt_rev,
        ], dim=-1) * valid_f.unsqueeze(-1)

        kin_rev = torch.stack([
            cos_th,
            sin_th,
            cos_dth,
            sin_dth,
            accel_rev,
        ], dim=-1) * valid_f.unsqueeze(-1)

        scalars_rev = scalars.float().clone()
        scalars_rev[:, 13:15] = scalars[:, 15:17].float()
        scalars_rev[:, 15:17] = scalars[:, 13:15].float()
        if not self.coord_only:
            scalars_rev[:, 22] = scalars[:, 23].float()
            scalars_rev[:, 23] = scalars[:, 22].float()

        return p_iso_rev, p_tilde_rev, ch3_rev, kin_rev, scalars_rev, rev_idx

    def forward_bidirectional_parity(
        self,
        p_iso: torch.Tensor,
        p_tilde: torch.Tensor,
        ch3: torch.Tensor,
        kin: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Z_2 Reynolds Parity Projection over the shared sequential Transformer:
          1. Runs `set_branch` ONCE on forward `(p_iso, p_tilde, ch3, mask)` (`S_L`-equivariant).
          2. Recomputes forward sequential `(s_bar, kin)` via the same float64 GPU path as
             `_build_reversed_seq_inputs_gpu` so `(T, T^rev)` are exact involutions on GPU,
             then batches `[fwd; rev]` (`2B`) through the sequential stem + 4-layer Transformer.
          3. Emits pure `+1` EVEN and `-1` ODD sequential representations (`0` extra parameters).
        """
        B, L, _ = p_tilde.shape
        valid_f_fp32 = mask.unsqueeze(-1).float()

        p_iso_rev, p_tilde_rev, ch3_rev, kin_rev, scalars_rev, rev_idx = self._build_reversed_seq_inputs_gpu(
            p_iso=p_iso,
            p_tilde=p_tilde,
            ch3=ch3,
            kin=kin,
            scalars=scalars,
            mask=mask,
        )
        # Re-apply involution once to obtain canonical float64-matched forward sequential inputs:
        # guarantees exact algebraic involution f_rev(T^rev) == f_fwd(T) to float32 bit precision!
        p_iso_fwd, p_tilde_fwd, ch3_fwd, kin_fwd, scalars_fwd, _ = self._build_reversed_seq_inputs_gpu(
            p_iso=p_iso_rev,
            p_tilde=p_tilde_rev,
            ch3=ch3_rev,
            kin=kin_rev,
            scalars=scalars_rev,
            mask=mask,
        )

        # S_L-equivariant Set-Attention branch runs ONCE on forward inputs (1x cost)
        h_set = self.set_branch(
            p_iso=p_iso_fwd,
            p_tilde=p_tilde_fwd,
            m_frac=ch3_fwd[..., 2:3],
            kappa_loc=ch3_fwd[..., 3:4],
            valid_mask=mask,
        )

        # Run sequential stem + Transformer on identical (B, S, D) shapes for fwd and rev
        # so TensorCore CTA tile offsets are bit-identical under CUDA bfloat16/TF32 autocast,
        # guaranteeing exact Z_2 Reynolds involution f_seq(T^rev) == f_seq_rev(T) to bit precision!
        def _run_seq_pass(
            p_iso_x: torch.Tensor,
            p_tilde_x: torch.Tensor,
            ch3_x: torch.Tensor,
            kin_x: torch.Tensor,
            scalars_x: torch.Tensor,
        ) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                p_asinh = torch.asinh(p_iso_x.float() / max(self.r_clip, 1e-6))
                four32 = self.fourier8(p_tilde_x)
                kin_emb = self.kin_mlp(kin_x.float())
                raw_pt = torch.cat([p_asinh, four32, ch3_x.float(), kin_emb], dim=-1) * valid_f_fp32
                x_pts_fp32 = self.point_mlp(raw_pt) * valid_f_fp32

                sc_f = scalars_x.float()
                endpt_in = torch.cat([
                    sc_f[:, 13:17],
                    sc_f[:, 4:6],
                    sc_f[:, 17:19],
                ], dim=-1)
                endpt_tok_fp32 = self.endpt_mlp(endpt_in).unsqueeze(1)
                stats_tok_fp32 = self.stats_mlp(sc_f).unsqueeze(1)

            work_dtype = x_pts_fp32.dtype
            if torch.is_autocast_enabled():
                work_dtype = torch.get_autocast_gpu_dtype()

            x_pts = x_pts_fp32.to(dtype=work_dtype)
            valid_f = mask.unsqueeze(-1).to(dtype=work_dtype)

            if L > 0:
                x_perm = (x_pts * valid_f).transpose(1, 2)
                c_out = 0.5 * (self.conv3(x_perm) + self.conv5(x_perm)).transpose(1, 2)
                x_pts = self.post_stem_norm(x_pts + c_out * valid_f) * valid_f

            vis_cnt = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_tok = (x_pts * valid_f).sum(dim=1, keepdim=True) / vis_cnt
            cls_tok = mean_tok + self.cls_bias.to(dtype=work_dtype)
            endpt_tok = endpt_tok_fp32.to(dtype=work_dtype)
            stats_tok = stats_tok_fp32.to(dtype=work_dtype)

            tokens = torch.cat([cls_tok, endpt_tok, stats_tok, x_pts], dim=1)
            zeros_aux_xy = torch.zeros((B, 3, 2), device=p_tilde.device, dtype=p_tilde_x.dtype)
            pos_xy = torch.cat([zeros_aux_xy, p_tilde_x], dim=1)
            coord_v_skip = torch.cat([zeros_aux_xy, p_tilde_x * mask.unsqueeze(-1).to(p_tilde_x.dtype)], dim=1)

            zeros_aux_s = torch.zeros((B, 3), device=p_tilde.device, dtype=torch.float32)
            pos_s = torch.cat([zeros_aux_s, ch3_x[..., 0].float()], dim=1)

            aux_valid = torch.ones((B, 3), device=mask.device, dtype=torch.bool)
            full_valid = torch.cat([aux_valid, mask], dim=1)

            tokens_pad, pad_r = _pad_to_mult8(tokens, dim=1, value=0.0)
            pos_xy_pad, _ = _pad_to_mult8(pos_xy, dim=1, value=0.0)
            pos_s_pad, _ = _pad_to_mult8(pos_s, dim=1, value=0.0)
            coord_v_pad, _ = _pad_to_mult8(coord_v_skip, dim=1, value=0.0)
            full_valid_pad, _ = _pad_to_mult8(full_valid, dim=1, value=0.0)

            cos, sin = self.rope.build_cos_sin(pos_xy_pad, pos_s_pad, n_aux=3)
            sdpa_key_mask = full_valid_pad.view(B, 1, 1, 3 + L + pad_r)
            rel_geo = (
                _build_rel_geo_interp(
                    pos_xy_pad, pos_s_pad, valid_tokens=full_valid_pad.bool(), n_aux=3, r_clip=self.r_clip
                )
                if self.v3_mode
                else None
            )

            h_cur = tokens_pad
            # Disable independent stochastic dropout across [fwd; rev] so exact Z_2 Reynolds
            # parity holds during Stage-1 training as well as evaluation (TrajMIQ-V3-06).
            for layer in self.layers:
                h_cur = layer(
                    h_cur,
                    self.rope,
                    cos,
                    sin,
                    sdpa_key_mask,
                    coord_v_skip=coord_v_pad,
                    disable_dropout=True,
                    rel_geo_interp=rel_geo,
                )
            return self.final_norm(h_cur).float()

        h_f = _run_seq_pass(p_iso_fwd, p_tilde_fwd, ch3_fwd, kin_fwd, scalars_fwd)
        h_r = _run_seq_pass(p_iso_rev, p_tilde_rev, ch3_rev, kin_rev, scalars_rev)

        h_cls_f, h_cls_r = h_f[:, 0, :], h_r[:, 0, :]
        h_endpt_f, h_endpt_r = h_f[:, 1, :], h_r[:, 1, :]
        h_stats_f, h_stats_r = h_f[:, 2, :], h_r[:, 2, :]
        h_seq_f = h_f[:, 3:3 + L, :] * valid_f_fp32
        h_seq_r = h_r[:, 3:3 + L, :] * valid_f_fp32

        idx_d = rev_idx.unsqueeze(-1).expand(B, L, self.d_model)
        h_seq_r_aligned = torch.gather(h_seq_r, 1, idx_d) * valid_f_fp32

        h_seq_even = 0.5 * (h_seq_f + h_seq_r_aligned)
        h_seq_odd = 0.5 * (h_seq_f - h_seq_r_aligned)

        return {
            "h_cls": h_cls_f,
            "h_endpt": h_endpt_f,
            "h_stats": h_stats_f,
            "h_seq": h_seq_f,
            "h_cls_even": 0.5 * (h_cls_f + h_cls_r),
            "h_cls_odd": 0.5 * (h_cls_f - h_cls_r),
            "h_endpt_even": 0.5 * (h_endpt_f + h_endpt_r),
            "h_endpt_odd": 0.5 * (h_endpt_f - h_endpt_r),
            "h_stats_even": 0.5 * (h_stats_f + h_stats_r),
            "h_stats_odd": 0.5 * (h_stats_f - h_stats_r),
            "h_seq_even": h_seq_even,
            "h_seq_odd": h_seq_odd,
            "h_set": h_set.float(),
            "p_iso": p_iso_fwd.float(),
            "p_tilde": p_tilde_fwd.float(),
            "p_rope": p_tilde_fwd.float(),
            "s_bar_sym": ch3_fwd[..., 0].float(),
            "vis_mask": mask,
        }

    def forward_visible_subsequence(
        self,
        p_iso: torch.Tensor,     # (B, L, 2)
        mask: torch.Tensor,      # (B, L) bool
        je_mask: torch.Tensor,   # (B, L) bool, True = masked JEPA target
        coord_only: Optional[bool] = None,
        erp_gap_iso: Optional[torch.Tensor] = None,
        ch3_orig: Optional[torch.Tensor] = None,
        scalars_orig: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compact visible vertices `V = mask & (~je_mask)`, recompute ALL per-point and
        global features strictly on `V` (zero masked-neighbor coordinate leakage!),
        and run `_forward_unmasked` on the compacted visible batch.
        """
        B, L, _ = p_iso.shape
        orig_vis_mask = mask & (~je_mask)
        # Zero masked coordinates BEFORE any empty_vis fallback so masked point 0 can NEVER leak!
        p_iso_safe = p_iso * orig_vis_mask.unsqueeze(-1).to(p_iso.dtype)
        ch3_safe = (
            ch3_orig * orig_vis_mask.unsqueeze(-1).to(ch3_orig.dtype)
            if ch3_orig is not None
            else None
        )
        vis_mask = orig_vis_mask
        empty_vis = ~vis_mask.any(dim=1)
        if bool(empty_vis.any()):
            vis_mask = vis_mask.clone()
            vis_mask[empty_vis, 0] = True

        # Stable sort puts True visible indices in contiguous prefix 0 .. |V_b|-1
        order = torch.argsort((~vis_mask).int(), dim=1, stable=True)  # (B, L)
        vis_counts = vis_mask.sum(dim=1)
        V_max = max(int(vis_counts.max().item()), 1) if B > 0 else 1
        vis_idx = order[:, :V_max]                                    # (B, V_max)
        mask_v = torch.arange(V_max, device=p_iso.device).unsqueeze(0) < vis_counts.unsqueeze(1)

        use_c_only = self.coord_only if coord_only is None else bool(coord_only)
        gap_t = erp_gap_iso if erp_gap_iso is not None else self.erp_gap_iso_buf
        sub_feats = recompute_subsequence_features_torch(
            p_iso=p_iso_safe,
            ch3_orig=ch3_safe,
            scalars_orig=scalars_orig,
            keep_mask=vis_mask,
            l_raw_override=vis_counts.float().clamp(min=1.0),
            r_clip=self.r_clip,
            l0_scale=self.l0_scale,
            l_arc0_scale=self.l_arc0_scale,
            t0_scale=self.t0_scale,
            v0_scale=self.v0_scale,
            coord_only=use_c_only,
            erp_gap_iso=gap_t,
        )
        out_v = self._forward_unmasked(
            p_iso=sub_feats["p_iso"],
            p_tilde=sub_feats["p_tilde"],
            ch3=sub_feats["ch3"],
            kin=sub_feats["kin"],
            scalars=sub_feats["scalars"],
            mask=sub_feats["mask"],
        )

        # Scatter compact visible outputs back into full-length (B, L, D) for callers expecting L
        h_seq_full = torch.zeros((B, L, self.d_model), device=p_iso.device, dtype=out_v["h_seq"].dtype)
        h_set_full = torch.zeros((B, L, self.d_set), device=p_iso.device, dtype=out_v["h_set"].dtype)
        h_seq_v_masked = out_v["h_seq"] * mask_v.unsqueeze(-1).to(out_v["h_seq"].dtype)
        h_set_v_masked = out_v["h_set"] * mask_v.unsqueeze(-1).to(out_v["h_set"].dtype)
        h_seq_full.scatter_(1, vis_idx.unsqueeze(-1).expand(B, V_max, self.d_model), h_seq_v_masked)
        h_set_full.scatter_(1, vis_idx.unsqueeze(-1).expand(B, V_max, self.d_set), h_set_v_masked)
        h_seq_full = h_seq_full * vis_mask.unsqueeze(-1).to(h_seq_full.dtype)
        h_set_full = h_set_full * vis_mask.unsqueeze(-1).to(h_set_full.dtype)

        return {
            "h_cls": out_v["h_cls"],
            "h_endpt": out_v["h_endpt"],
            "h_stats": out_v["h_stats"],
            "h_seq": h_seq_full,
            "h_set": h_set_full,
            "h_seq_vis": out_v["h_seq"],
            "h_set_vis": out_v["h_set"],
            "p_tilde_vis": sub_feats["p_tilde"],
            "s_bar_vis": sub_feats["ch3"][..., 0],
            "mask_vis": mask_v,
            "vis_idx": vis_idx,
            "vis_mask": orig_vis_mask,
            "p_iso": p_iso_safe,
            "p_tilde": sub_feats["p_tilde"],
            "p_rope": p_iso_safe.clamp(-self.r_clip, self.r_clip),
        }

    def forward(
        self,
        p_tilde: torch.Tensor,                  # (B, L, 2)
        ch3: torch.Tensor,                      # (B, L, 9)
        kin: torch.Tensor,                      # (B, L, 5)
        scalars: torch.Tensor,                  # (B, 24)
        mask: torch.Tensor,                     # (B, L) bool, True = valid point
        je_mask: Optional[torch.Tensor] = None, # (B, L) bool, True = masked JEPA target
        p_iso: Optional[torch.Tensor] = None,   # (B, L, 2) unclipped isotropic coords
        bidirectional_parity: bool = False,     # TrajMIQ v3 Z_2 Reynolds parity projection
    ) -> Dict[str, torch.Tensor]:
        p_iso_use = p_tilde if p_iso is None else p_iso
        # Upgrade legacy 8-channel ch3 seamlessly if passed by an external synthetic test
        if ch3.shape[-1] < POINT_AUX_DIM:
            ch3 = F.pad(ch3, (0, POINT_AUX_DIM - ch3.shape[-1]))
        if je_mask is not None:
            if bidirectional_parity:
                raise ValueError(
                    "TrajMIQBackbone.forward received both `je_mask` and `bidirectional_parity=True`; "
                    "visible-subsequence masking (`je_mask`) and Z_2 Reynolds parity projection are mutually exclusive."
                )
            return self.forward_visible_subsequence(
                p_iso=p_iso_use,
                mask=mask,
                je_mask=je_mask,
                coord_only=self.coord_only,
                ch3_orig=ch3,
                scalars_orig=scalars,
            )
        if bidirectional_parity:
            return self.forward_bidirectional_parity(
                p_iso=p_iso_use,
                p_tilde=p_tilde,
                ch3=ch3,
                kin=kin,
                scalars=scalars,
                mask=mask,
            )
        return self._forward_unmasked(
            p_iso=p_iso_use,
            p_tilde=p_tilde,
            ch3=ch3,
            kin=kin,
            scalars=scalars,
            mask=mask,
        )
