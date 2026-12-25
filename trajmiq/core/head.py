"""
TrajMIQ v2.6 Geometric Embedding Head, Hard Structural Parity Masking,
Polar-Retracted Stiefel Manifold Frames, Cross-Attention JEPA Predictors,
and Unified Hybrid Riemannian-Stiefel / AdamW Optimizer (PVLDB Vol. 20).

Width-parametric M = 16 contiguous blocks (`D = 16 * d_sub`, `D in {64, 128, 256, 512}`,
`d_sub = Q in {4, 8, 16, 32}`) with exact orientation-reversal parity (Proposition 1):
  - B0, B1   (+1 EVEN)      : Raw unclipped `p_iso` x/y LGL quantiles + pinned pre-compaction `raw_mbr_iso`
  - B2..B5   (+1 EVEN)      : `St(d_set + 3, 4)` LGL quantiles over `[h_set, asinh(p_iso/R_clip), kappa_loc]`
  - B6..B7   (SEQUENTIAL)   : `St(d_model + 2, 2)` LGL quantiles over `[h_seq, asinh(p_iso/R_clip)]`
  - B8       (+1 EVEN)      : `(u_1 + u_2)/sqrt(2)` continuous segment-clipped half-curve LGL quantiles
  - B9       (-1 ODD)       : `(u_1 - u_2)/sqrt(2)` continuous segment-clipped half-curve LGL quantiles
  - B10      (+1 EVEN)      : Continuous polygonal mirror dyadic Haar differences + even Levy diff
  - B11..B13 (-1 ODD)       : Continuous polygonal mirror dyadic Haar sums + concentric Carnot Levy areas
  - B14      (EXTENSIVE)    : Pre-compaction `[L_raw/L_0, L_arc/L_arc_0, rad_or_erp/L_0, moment, L_raw/L_0 * f_res(h_cls)]`
  - B15      (SEQUENTIAL)   : `St(3*d_model [+ 4], d_sub)` over `[h_cls, h_endpt, h_stats, endpoints]`

Strict Invariants:
  1. ZERO L2 sphere normalization (`F.normalize` does not appear anywhere in this module).
  2. All Head blocks and MeasureGateBank execute strictly in FP32 (`autocast(enabled=False)`).
  3. Non-learned binary mask `M_haus` zeroes all non-even blocks `{B6, B7, B9, B11..B15}`,
     guaranteeing `||Phi_haus(T) - Phi_haus(T^rev)||_2 == 0` identically.
  4. Polar retraction `U (U^T U)^{-1/2}` via FP32 `eigh` maintains `||U^T U - I||_F < 1e-6`
     with smooth C^inf dependence and zero column-order bias.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import (
    HexagonalMultiScale2DRoPE,
    TrajMIQBackbone,
    SwiGLUFFN,
    _pad_to_mult8,
    _rotate_half_pairs,
)
from .constants import (
    LEVY_EPS_DEFAULT,
    METRIC_NAMES,
    NUM_HEAD_BLOCKS,
    RAW_B14_DIM,
    R_CLIP_DEFAULT,
    STRUCTURAL_BLOCK_MASKS,
    STRUCTURAL_BLOCK_MASKS_V3,
    VALID_EMBED_DIMS,
)

SUPPORTED_METRICS: Tuple[str, ...] = METRIC_NAMES


def device_supports_native_bf16(device: torch.device) -> bool:
    """Return True only on Ampere+ CUDA GPUs (compute capability >= 8.0)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        major, _ = torch.cuda.get_device_capability(idx)
        return major >= 8
    except Exception:
        return False


def device_supports_fast_amp(device: torch.device) -> bool:
    """
    Return True only on Volta+ Tensor Core CUDA GPUs (compute capability >= 7.0).
    Pascal GP102 (`sm_61`, GTX 1080 Ti) has 1/64-rate FP16 (0.177 vs 11.34 TFLOPS FP32),
    so `sm_61` MUST execute in native FP32 (`use_amp = False`) for ~20x faster throughput.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        major, _ = torch.cuda.get_device_capability(idx)
        return major >= 7
    except Exception:
        return False


def configure_cuda_precision() -> None:
    """Enable TF32 matmul/cuDNN on Ampere/Ada/Blackwell GPUs for fast Transformer compute."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def configure_cpu_threads(default_threads: int = 4) -> None:
    """Cap intra-op CPU threads so multi-GPU parallel runs never thrash CPU cores."""
    n_thr = int(os.environ.get("OMP_NUM_THREADS", str(default_threads)))
    torch.set_num_threads(max(1, n_thr))


# ---------------------------------------------------------------------------
# Exact Legendre-Gauss-Lobatto (LGL) Quadrature on [0, 1]
# ---------------------------------------------------------------------------

def legendre_gauss_lobatto_01(Q: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact Legendre-Gauss-Lobatto nodes q in [0, 1] and weights omega > 0
    (sum(omega) == 1.0) in float64 via Newton-Raphson on P'_{Q-1}(xi) = 0.
    Guarantees q[0] == 0.0 and q[-1] == 1.0 identically and exact polynomial
    integration up to degree 2Q - 3 (Theorem 1(iii)).
    """
    assert Q >= 2, f"Gauss-Lobatto requires Q >= 2, got {Q}"
    if Q == 2:
        return np.array([0.0, 1.0], dtype=np.float64), np.array([0.5, 0.5], dtype=np.float64)

    n = Q - 1
    xi = -np.cos(np.pi * np.arange(Q, dtype=np.float64) / n)
    xi[0] = -1.0
    xi[-1] = 1.0

    P = np.zeros((Q, Q), dtype=np.float64)
    for _ in range(64):
        P[:, 0] = 1.0
        P[:, 1] = xi
        for k in range(2, Q):
            P[:, k] = ((2 * k - 1) * xi * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k
        delta = np.zeros_like(xi)
        delta[1:-1] = (xi[1:-1] * P[1:-1, n] - P[1:-1, n - 1]) / (Q * P[1:-1, n])
        xi[1:-1] -= delta[1:-1]
        if np.max(np.abs(delta[1:-1])) < 1e-15:
            break

    P[:, 0] = 1.0
    P[:, 1] = xi
    for k in range(2, Q):
        P[:, k] = ((2 * k - 1) * xi * P[:, k - 1] - (k - 1) * P[:, k - 2]) / k

    weights_m11 = 2.0 / (n * Q * (P[:, n] ** 2))
    nodes_01 = 0.5 * (xi + 1.0)
    nodes_01[0] = 0.0
    nodes_01[-1] = 1.0
    # Palindrome-symmetrize nodes & weights in FP64 so q_{Q-1-k} == 1 - q_k identically
    nodes_01 = 0.5 * (nodes_01 + (1.0 - nodes_01[::-1]))
    nodes_01[0] = 0.0
    nodes_01[-1] = 1.0
    weights_01 = 0.25 * (weights_m11 + weights_m11[::-1])
    weights_01 /= weights_01.sum()
    return nodes_01, weights_01


# ---------------------------------------------------------------------------
# Polar-Retracted Stiefel Manifold Frame & Hybrid Riemannian Optimizer
# ---------------------------------------------------------------------------

class _ExactPolarRetractFn(torch.autograd.Function):
    """
    Differentiable Polar Retraction onto St(n, p):
      Forward : Exact FP64 SVD polar factor Q = U_svd V_svd^T (C^inf on full-rank matrices).
      Backward: Exact nonsingular Sylvester / Higham (Theorem 8.12) Fréchet adjoint
                dividing ONLY by (sigma_i + sigma_j >= 2e-12), NEVER by (sigma_i - sigma_j),
                eliminating NaN/Inf gradients at exact repeated singular values (e.g. U^T U = I_p).
    """

    @staticmethod
    def forward(ctx, a: torch.Tensor) -> torch.Tensor:
        orig_dtype = a.dtype
        orig_dev = a.device
        a64 = a.detach().to(device="cpu", dtype=torch.float64)
        n, p = a64.shape
        transposed = n < p
        if transposed:
            a64 = a64.T
            n, p = a64.shape
        u_s, s_s, vh_s = torch.linalg.svd(a64, full_matrices=False)
        if bool(torch.any(s_s < 1e-9)):
            a64 = a64 + 1e-5 * torch.eye(n, p, dtype=torch.float64)
            u_s, s_s, vh_s = torch.linalg.svd(a64, full_matrices=False)
        is_degenerate = bool(torch.any(s_s < 1e-9))
        s_safe = s_s.clamp(min=1e-12)
        q64 = u_s @ vh_s
        v64 = vh_s.T
        ctx.save_for_backward(q64, v64, s_safe)
        ctx.is_degenerate = is_degenerate
        ctx.transposed = transposed
        ctx.orig_dtype = orig_dtype
        ctx.orig_dev = orig_dev
        out64 = q64.T if transposed else q64
        return out64.to(device=orig_dev, dtype=orig_dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q64, v64, s_safe = ctx.saved_tensors
        g64 = grad_out.detach().to(device="cpu", dtype=torch.float64)
        if ctx.transposed:
            g64 = g64.T
        qt_g = q64.T @ g64
        if ctx.is_degenerate:
            # Exact Riemannian Stiefel tangent projection when A remains rank-deficient:
            # G_tan = G - Q sym(Q^T G), completely free of singular-value division.
            grad_a64 = g64 - 0.5 * (q64 @ (qt_g + qt_g.T))
        else:
            skew = qt_g - qt_g.T
            v_skew_v = v64.T @ skew @ v64
            denom = (s_safe.unsqueeze(1) + s_safe.unsqueeze(0)).clamp(min=2e-12)
            m = v64 @ (v_skew_v / denom) @ v64.T
            proj_perp = g64 - q64 @ qt_g
            s_inv = (v64 / s_safe.unsqueeze(0)) @ v64.T
            grad_a64 = q64 @ m + proj_perp @ s_inv
        if ctx.transposed:
            grad_a64 = grad_a64.T
        return grad_a64.to(device=ctx.orig_dev, dtype=ctx.orig_dtype)


def polar_retract_matrix(a: torch.Tensor) -> torch.Tensor:
    """
    Exact Polar retraction onto St(n, p):
      Pi_polar(A) = A (A^T A)^{-1/2} = U_svd V_svd^T
    Computed in FP64 via CPU LAPACK with nonsingular Sylvester backward when
    autograd is active. Smooth (C^inf on full-rank matrices), closest Stiefel
    matrix in Frobenius norm, and zero column-ordering bias.
    """
    with torch.amp.autocast("cuda", enabled=False):
        n, p = a.shape
        if not (torch.is_grad_enabled() and a.requires_grad):
            ad = a.detach().to(device="cpu", dtype=torch.float64)
            transposed = n < p
            if transposed:
                ad = ad.T
                n, p = ad.shape
            u_s, s_s, vh_s = torch.linalg.svd(ad, full_matrices=False)
            if bool(torch.any(s_s < 1e-9)):
                ad = ad + 1e-5 * torch.eye(n, p, dtype=torch.float64)
                u_s, _, vh_s = torch.linalg.svd(ad, full_matrices=False)
            q = (u_s @ vh_s).T if transposed else (u_s @ vh_s)
            return q.to(device=a.device, dtype=torch.float32)

        return _ExactPolarRetractFn.apply(a.float())


class StiefelFrame(nn.Module):
    """
    Orthonormal frame U in St(d_in, n_dirs) with U^T U = I_{n_dirs}.
    Maintained on St(d_in, n_dirs) via Polar retraction (`||U^T U - I||_F < 1e-6`).
    """

    def __init__(self, d_in: int, n_dirs: int, use_qr: bool = True):
        super().__init__()
        assert 1 <= n_dirs <= d_in, f"Require 1 <= n_dirs ({n_dirs}) <= d_in ({d_in})"
        self.d_in = int(d_in)
        self.n_dirs = int(n_dirs)
        self.use_qr = bool(use_qr)
        init = torch.randn(self.d_in, self.n_dirs, dtype=torch.float32)
        u0 = polar_retract_matrix(init) if self.use_qr else (init / math.sqrt(self.d_in))
        self.u_raw = nn.Parameter(u0)
        self._retracted_version: int = self.u_raw._version if self.use_qr else -1

    def _apply(self, fn):
        super()._apply(fn)
        if self.use_qr and hasattr(self, "u_raw"):
            self._retracted_version = self.u_raw._version
        return self

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if self.use_qr:
            self.retract_inplace()
        return res

    def get_frame(self) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            u = self.u_raw.float()
            if not self.use_qr:
                return u
            # Zero-sync fast path when u_raw has not been mutated since last retract_inplace()
            if self._retracted_version == self.u_raw._version:
                return u
            # External mutation (e.g. standard AdamW step in a test): check in FP64 (avoids TF32 ~1e-4 floor)
            with torch.no_grad():
                u64 = u.detach().double()
                eye64 = torch.eye(self.n_dirs, device=u.device, dtype=torch.float64)
                off = float(torch.linalg.norm(u64.T @ u64 - eye64, ord="fro").item())
            if off <= 1e-5:
                self._retracted_version = self.u_raw._version
                return u
            return polar_retract_matrix(u)

    @torch.no_grad()
    def retract_inplace(self) -> None:
        if self.use_qr:
            self.u_raw.copy_(polar_retract_matrix(self.u_raw))
            self._retracted_version = self.u_raw._version

    @torch.no_grad()
    def ortho_error(self) -> float:
        u64 = self.get_frame().detach().double()
        eye64 = torch.eye(self.n_dirs, device=u64.device, dtype=torch.float64)
        return float(torch.linalg.norm(u64.T @ u64 - eye64, ord="fro").item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return x.float() @ self.get_frame()


class TrajMIQHybridOptimizer(torch.optim.Optimizer):
    """
    Unified single `torch.optim.Optimizer` combining:
      - Standard decoupled AdamW on Euclidean parameter groups (`is_stiefel=False`)
      - Polar-Retracted Riemannian Adam with scalar manifold-invariant second moment
        and tangent-space vector transport on Stiefel parameter groups (`is_stiefel=True`).

    Because ALL parameters live inside ONE `Optimizer` instance, `torch.cuda.amp.GradScaler`
    shares `found_inf` atomically across both Euclidean and Stiefel parameters!
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        defaults = dict(
            lr=float(lr),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
            is_stiefel=False,
        )
        super().__init__(params, defaults)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        lr_backbone: float = 3e-4,
        lr_head: float = 3e-4,
        lr_stiefel: Optional[float] = None,
        lr_gates: Optional[float] = None,
        weight_decay: float = 1e-2,
        betas: Tuple[float, float] = (0.9, 0.999),
        ambient_stiefel: bool = False,
    ) -> "TrajMIQHybridOptimizer":
        lr_st = float(lr_head if lr_stiefel is None else lr_stiefel)
        lr_gt = float(lr_head if lr_gates is None else lr_gates)

        stiefel_param_ids = set()
        unconstrained_frame_ids = set()
        for m in model.modules():
            if isinstance(m, StiefelFrame):
                if m.use_qr:
                    stiefel_param_ids.add(id(m.u_raw))
                else:
                    unconstrained_frame_ids.add(id(m.u_raw))

        bb_decay, bb_nodecay = [], []
        hd_decay, hd_nodecay = [], []
        gate_params, stiefel_params = [], []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in stiefel_param_ids:
                stiefel_params.append(p)
            elif id(p) in unconstrained_frame_ids:
                hd_nodecay.append(p)
            elif name.startswith("gates.") or ".gates." in name:
                gate_params.append(p)
            elif name.startswith("backbone.") or ".backbone." in name:
                if (
                    p.ndim < 2
                    or name.endswith(".bias")
                    or "norm" in name.lower()
                    or "bias_table" in name.lower()
                    or getattr(p, "_no_weight_decay", False)
                ):
                    bb_nodecay.append(p)
                else:
                    bb_decay.append(p)
            else:
                if (
                    p.ndim < 2
                    or name.endswith(".bias")
                    or "norm" in name.lower()
                    or "bias_table" in name.lower()
                    or getattr(p, "_no_weight_decay", False)
                ):
                    hd_nodecay.append(p)
                else:
                    hd_decay.append(p)

        groups = []
        if bb_decay:
            groups.append({"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay, "is_stiefel": False})
        if bb_nodecay:
            groups.append({"params": bb_nodecay, "lr": lr_backbone, "weight_decay": 0.0, "is_stiefel": False})
        if hd_decay:
            groups.append({"params": hd_decay, "lr": lr_head, "weight_decay": weight_decay, "is_stiefel": False})
        if hd_nodecay:
            groups.append({"params": hd_nodecay, "lr": lr_head, "weight_decay": 0.0, "is_stiefel": False})
        if gate_params:
            groups.append({"params": gate_params, "lr": lr_gt, "weight_decay": 0.0, "is_stiefel": False})
        if stiefel_params:
            groups.append({
                "params": stiefel_params,
                "lr": lr_st,
                "weight_decay": 0.0,
                "is_stiefel": not bool(ambient_stiefel),
            })

        return cls(groups, lr=lr_backbone, betas=betas, weight_decay=weight_decay)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            is_stiefel = bool(group.get("is_stiefel", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("TrajMIQHybridOptimizer does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    if is_stiefel:
                        state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float64)
                        state["exp_avg_sq_scalar"] = torch.zeros((), device=p.device, dtype=torch.float64)
                    else:
                        state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)

                state["step"] += 1
                t = state["step"]
                bc1 = 1.0 - (beta1 ** t)
                bc2 = 1.0 - (beta2 ** t)

                if is_stiefel:
                    u = p.data.double()
                    g = grad.data.double()
                    # Project ambient gradient onto T_U St(n, k) in FP64 (zero TF32 leakage)
                    sym_ug = 0.5 * (u.T @ g + g.T @ u)
                    g_tan = g - u @ sym_ug

                    m = state["exp_avg"]
                    if m.dtype != torch.float64:
                        m = m.double()
                        state["exp_avg"] = m
                    v = state["exp_avg_sq_scalar"]
                    if v.dtype != torch.float64:
                        v = v.double()
                        state["exp_avg_sq_scalar"] = v
                    m.mul_(beta1).add_(g_tan, alpha=1.0 - beta1)
                    g_ms = (g_tan * g_tan).mean()
                    v.mul_(beta2).add_(g_ms, alpha=1.0 - beta2)

                    m_hat = m / bc1
                    v_hat = v / bc2
                    raw_dir = m_hat / (torch.sqrt(v_hat) + eps)
                    # Re-project momentum direction onto T_U St(n, k)
                    delta_tan = raw_dir - u @ (0.5 * (u.T @ raw_dir + raw_dir.T @ u))

                    # Riemannian DESCENT step + Polar retraction onto St(n, k)
                    a = u - lr * delta_tan
                    u_new_f32 = polar_retract_matrix(a)
                    u_new = u_new_f32.double()

                    # Vector transport of first moment onto T_{U_new} St(n, k)
                    m_trans = m - u_new @ (0.5 * (u_new.T @ m + m.T @ u_new))
                    m.copy_(m_trans)
                    p.copy_(u_new_f32.to(dtype=p.dtype))
                else:
                    w = p.data.float()
                    g = grad.data.float()
                    if wd != 0.0:
                        w.mul_(1.0 - lr * wd)
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    denom = (v / bc2).sqrt().add_(eps)
                    step_size = lr / bc1
                    w.addcdiv_(m, denom, value=-step_size)
                    p.copy_(w.to(dtype=p.dtype))

        return loss


# Alias for external callers
RiemannianStiefelAdam = TrajMIQHybridOptimizer


# ---------------------------------------------------------------------------
# Value-Sorted Measure-Canonical Weighted LGL Quantiles (Theorem 1 & Prop 1)
# ---------------------------------------------------------------------------

def canonical_weighted_lgl_quantiles(
    proj: torch.Tensor,          # (B, L, R) FP32
    weights: torch.Tensor,       # (B, L) non-negative FP32
    valid_mask: torch.Tensor,    # (B, L) bool
    qlev: torch.Tensor,          # (Q,) FP32 in [0, 1]
    quad_scale: torch.Tensor,    # (Q,) FP32
    pin_endpoints: bool = True,
    endpoint_minmax_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Measure-canonical weighted empirical quantiles in FP32 over `(B, L, R)`.

    Aggregates weights across identical projection values (`s_vals[:, j] == s_vals[:, j-1]`)
    into distinct sorted atoms `(group_val, group_w)`, making the empirical quantile
    function a pure functional of the pushforward probability measure `sum_i w_i delta_{v_i}`
    — 100% invariant to vertex order, duplicate vertices, and orientation reversal `T -> T^rev`!
    """
    with torch.amp.autocast("cuda", enabled=False):
        proj_f = proj.float()
        B, L, R = proj_f.shape
        Q = int(qlev.shape[0])
        BR = B * R

        # Guard against degenerate rows with zero positive-weight valid tokens
        w_pos = valid_mask & (weights.float() > 0.0)
        has_pos = w_pos.any(dim=1)
        eff_valid = w_pos.clone()
        if bool((~has_pos).any()):
            fallback_mask = valid_mask.clone()
            empty_all = ~fallback_mask.any(dim=1)
            if bool(empty_all.any()):
                fallback_mask[empty_all, 0] = True
            eff_valid = torch.where(has_pos.unsqueeze(1), eff_valid, fallback_mask)

        w_raw = torch.where(
            has_pos.unsqueeze(1),
            torch.where(eff_valid, weights.float(), torch.zeros_like(weights.float())),
            torch.where(eff_valid, torch.ones_like(weights.float()), torch.zeros_like(weights.float())),
        )

        # Sort projection values ascending with invalid tokens placed strictly at +inf
        proj_br = proj_f.permute(0, 2, 1).contiguous().view(BR, L)
        valid_br = eff_valid.unsqueeze(1).expand(B, R, L).reshape(BR, L)
        w_br = w_raw.unsqueeze(1).expand(B, R, L).reshape(BR, L)

        proj_masked = proj_br.masked_fill(~valid_br, float("inf"))
        s_vals, sort_idx = torch.sort(proj_masked, dim=1)  # (BR, L)
        s_w = torch.gather(w_br, 1, sort_idx)              # (BR, L)

        valid_cnt = valid_br.sum(dim=1).clamp(min=1)       # (BR,)
        last_valid = (valid_cnt - 1).unsqueeze(1)          # (BR, 1)
        pos_idx = torch.arange(L, device=proj.device).unsqueeze(0)
        is_sorted_valid = pos_idx < valid_cnt.unsqueeze(1)

        # Replace +inf padding tail BEFORE any multiplication so `0.0 * inf` never occurs!
        y_min = s_vals[:, 0:1]                             # (BR, 1)
        y_max = torch.gather(s_vals, 1, last_valid)        # (BR, 1)
        s_vals_clean = torch.where(is_sorted_valid, s_vals, y_max)
        s_w = torch.where(is_sorted_valid, s_w, torch.zeros_like(s_w))

        w_sum = s_w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        s_w_norm = s_w / w_sum

        if L == 1:
            interp = s_vals_clean.expand(BR, Q)
        else:
            # Group identical sorted values into measure-canonical atoms
            new_atom = torch.zeros((BR, L), dtype=torch.bool, device=proj.device)
            new_atom[:, 1:] = is_sorted_valid[:, 1:] & (s_vals_clean[:, 1:] != s_vals_clean[:, :-1])
            gid = torch.cumsum(new_atom.long(), dim=1)     # (BR, L), invalid tail stays at last atom `n_atoms - 1`
            n_atoms = gid[:, -1:] + 1                      # (BR, 1) in [1 .. L]

            group_w = torch.zeros((BR, L), dtype=torch.float32, device=proj.device)
            group_wy = torch.zeros((BR, L), dtype=torch.float32, device=proj.device)
            group_w.scatter_add_(1, gid, s_w_norm)
            group_wy.scatter_add_(1, gid, s_w_norm * s_vals_clean)

            is_atom_valid = pos_idx < n_atoms
            group_val = torch.where(
                is_atom_valid,
                group_wy / group_w.clamp(min=1e-12),
                y_max,
            )

            cum_mid = torch.cumsum(group_w, dim=1) - 0.5 * group_w
            c_first = cum_mid[:, 0:1]
            last_atom = (n_atoms - 1).clamp(min=0)
            c_last = torch.gather(cum_mid, 1, last_atom)
            span = c_last - c_first
            single_atom = (n_atoms <= 1) | (span < 1e-12)

            knots = torch.where(
                is_atom_valid & (~single_atom),
                ((cum_mid - c_first) / span.clamp(min=1e-12)).clamp(0.0, 1.0),
                torch.ones_like(cum_mid),
            )
            knots[:, 0] = 0.0

            q_targets = qlev.float().view(1, Q).expand(BR, Q).contiguous()
            hi = torch.searchsorted(knots, q_targets, right=False).clamp(min=1, max=max(L - 1, 1))
            lo = (hi - 1).clamp(min=0)

            k_lo = torch.gather(knots, 1, lo)
            k_hi = torch.gather(knots, 1, hi)
            v_lo = torch.gather(group_val, 1, lo)
            v_hi = torch.gather(group_val, 1, hi)
            alpha = ((q_targets - k_lo) / (k_hi - k_lo).clamp(min=1e-12)).clamp(0.0, 1.0)
            interp_raw = v_lo + alpha * (v_hi - v_lo)
            interp = torch.where(single_atom.expand(BR, Q), y_max.expand(BR, Q), interp_raw)

        if pin_endpoints:
            interp = interp.clone()
            if endpoint_minmax_override is not None:
                ov_min, ov_max = endpoint_minmax_override  # each (B, R)
                interp[:, 0] = ov_min.float().reshape(BR)
                interp[:, -1] = ov_max.float().reshape(BR)
            else:
                interp[:, 0] = y_min.squeeze(1)
                interp[:, -1] = y_max.squeeze(1)

        out = interp.view(B, R, Q) * quad_scale.float().view(1, 1, Q)
        return out.reshape(B, R * Q)


class StiefelGaussLobattoQuantile(nn.Module):
    """
    Projects point features H in R^{B x L x d_in} onto U in St(d_in, R) and
    extracts Q measure-canonical Legendre-Gauss-Lobatto quantiles per slice in FP32.
    """

    def __init__(
        self,
        d_in: int,
        n_slices: int,
        n_quantiles: int,
        use_qr: bool = True,
        use_gauss_lobatto: bool = True,
    ):
        super().__init__()
        self.n_slices = int(n_slices)
        self.n_quantiles = int(n_quantiles)
        self.use_gauss_lobatto = bool(use_gauss_lobatto)
        self.frame = StiefelFrame(d_in, n_slices, use_qr=use_qr)

        if use_gauss_lobatto:
            q_np, w_np = legendre_gauss_lobatto_01(n_quantiles)
        else:
            q_np = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / float(n_quantiles)
            w_np = np.full(n_quantiles, 1.0 / float(n_quantiles), dtype=np.float64)
        self.register_buffer("qlev", torch.tensor(q_np, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "quad_scale",
            torch.tensor(np.sqrt(w_np / float(n_slices)), dtype=torch.float32),
            persistent=True,
        )

    def forward(
        self,
        h: torch.Tensor,          # (B, L, d_in)
        weights: torch.Tensor,    # (B, L)
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> torch.Tensor:
        proj = self.frame(h)      # (B, L, R) FP32
        return canonical_weighted_lgl_quantiles(
            proj=proj,
            weights=weights,
            valid_mask=valid_mask,
            qlev=self.qlev,
            quad_scale=self.quad_scale,
            pin_endpoints=self.use_gauss_lobatto,
        )


# ---------------------------------------------------------------------------
# Continuous Segment-Clipped Half-Curve Quantiles (B8 +1 EVEN, B9 -1 ODD)
# ---------------------------------------------------------------------------

class HalfCurveSymmetricQuantilePair(nn.Module):
    """
    Shared `St(d_set + 2, 1)` projection onto scalar vertex values `z_i`, integrated
    into `u_1 in D_w C_Q` on `[0, 0.5]` and `u_2 in D_w C_Q` on `[0.5, 1.0]` using
    continuous polygonal segment clipping (including the exact interpolated midpoint
    atom `z_mid` on any segment crossing `s_bar = 0.5`).

    Returns:
      B8 = (u_1 + u_2) / sqrt(2)   (+1 EVEN: B8(T^rev) == +B8(T) identically)
      B9 = (u_1 - u_2) / sqrt(2)   (-1 ODD:  B9(T^rev) == -B9(T) identically)
    """

    def __init__(
        self,
        d_in: int,
        n_quantiles: int,
        n_slices: int = 1,
        use_qr: bool = True,
        use_gauss_lobatto: bool = True,
    ):
        super().__init__()
        self.n_quantiles = int(n_quantiles)
        self.n_slices = int(n_slices)
        self.use_gauss_lobatto = bool(use_gauss_lobatto)
        self.frame = StiefelFrame(d_in, self.n_slices, use_qr=use_qr)
        if use_gauss_lobatto:
            q_np, w_np = legendre_gauss_lobatto_01(n_quantiles)
        else:
            q_np = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / float(n_quantiles)
            w_np = np.full(n_quantiles, 1.0 / float(n_quantiles), dtype=np.float64)
        self.register_buffer("qlev", torch.tensor(q_np, dtype=torch.float32), persistent=True)
        self.register_buffer(
            "quad_scale",
            torch.tensor(np.sqrt(w_np / float(self.n_slices)), dtype=torch.float32),
            persistent=True,
        )

    def forward(
        self,
        z_set_in: torch.Tensor,   # (B, L, d_in)
        s_bar: torch.Tensor,      # (B, L) in [0, 1]
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            z = self.frame(z_set_in)  # (B, L, R) FP32
            B, L, R = z.shape
            sb = s_bar.float()

            if L <= 1:
                u1 = canonical_weighted_lgl_quantiles(
                    z, torch.ones((B, L), device=z.device), valid_mask,
                    self.qlev, self.quad_scale, pin_endpoints=self.use_gauss_lobatto,
                )
                return u1 * math.sqrt(2.0), torch.zeros_like(u1)

            edge_valid = valid_mask[:, :-1] & valid_mask[:, 1:]  # (B, L-1)
            s0 = sb[:, :-1]
            s1 = sb[:, 1:]
            ds_s = (s1 - s0).clamp(min=0.0) * edge_valid.float()

            # Fractional parameter lengths in [0, 0.5] and [0.5, 1.0]
            len1 = (torch.clamp(s1, max=0.5) - torch.clamp(s0, max=0.5)).clamp(min=0.0) * edge_valid.float()
            len2 = (torch.clamp(s1, min=0.5) - torch.clamp(s0, min=0.5)).clamp(min=0.0) * edge_valid.float()

            crosses = edge_valid & (s0 < 0.5) & (s1 > 0.5)  # at most 1 edge per trajectory!
            alpha_mid = torch.where(
                crosses,
                ((0.5 - s0) / ds_s.clamp(min=1e-12)).clamp(0.0, 1.0),
                torch.zeros_like(s0),
            )
            # Symmetrized linear interpolation (1 - a)*z0 + a*z1 == a*z1 + (1 - a)*z0 across R slices
            z0_e = z[:, :-1, :]  # (B, L-1, R)
            z1_e = z[:, 1:, :]   # (B, L-1, R)
            alpha_3 = alpha_mid.unsqueeze(-1)
            z_mid_cand = (1.0 - alpha_3) * z0_e + alpha_3 * z1_e
            has_cross = crosses.any(dim=1, keepdim=True)     # (B, 1)
            crosses_3 = crosses.float().unsqueeze(-1)        # (B, L-1, 1)
            z_mid = (z_mid_cand * crosses_3).sum(dim=1, keepdim=True) / crosses_3.sum(dim=1, keepdim=True).clamp(min=1.0)

            # Extended vertex array of length L + 1 (last slot holds z_mid when has_cross)
            z_ext = torch.cat([z, z_mid], dim=1)  # (B, L+1, R)
            w1 = torch.zeros((B, L + 1), dtype=torch.float32, device=z.device)
            w2 = torch.zeros((B, L + 1), dtype=torch.float32, device=z.device)

            wholly_left = edge_valid & (~crosses) & (len1 > 0.0)
            wholly_right = edge_valid & (~crosses) & (len2 > 0.0)

            w1[:, :-2] = w1[:, :-2] + 0.5 * len1 * wholly_left.float()
            w1[:, 1:-1] = w1[:, 1:-1] + 0.5 * len1 * wholly_left.float()
            # Crossing edge left piece connects vertex i to midpoint slot L
            w1[:, :-2] = w1[:, :-2] + 0.5 * len1 * crosses.float()
            w1[:, L] = w1[:, L] + (0.5 * len1 * crosses.float()).sum(dim=1)

            w2[:, :-2] = w2[:, :-2] + 0.5 * len2 * wholly_right.float()
            w2[:, 1:-1] = w2[:, 1:-1] + 0.5 * len2 * wholly_right.float()
            # Crossing edge right piece connects midpoint slot L to vertex i+1
            w2[:, L] = w2[:, L] + (0.5 * len2 * crosses.float()).sum(dim=1)
            w2[:, 1:-1] = w2[:, 1:-1] + 0.5 * len2 * crosses.float()

            # Degenerate zero-arc fallback (all points coincident -> s_bar = linspace -> handled above;
            # if still zero total weight on a single-valid-point row, assign uniform to valid)
            val_ext = torch.cat([valid_mask, has_cross], dim=1)
            no_w1 = (w1.sum(dim=1) <= 1e-12)
            no_w2 = (w2.sum(dim=1) <= 1e-12)
            if bool(no_w1.any() or no_w2.any()):
                fb = torch.cat([valid_mask.float(), torch.zeros((B, 1), device=z.device)], dim=1)
                w1 = torch.where(no_w1.unsqueeze(1), fb, w1)
                w2 = torch.where(no_w2.unsqueeze(1), fb, w2)

            u1 = canonical_weighted_lgl_quantiles(
                z_ext, w1, val_ext & (w1 > 0.0),
                self.qlev, self.quad_scale, pin_endpoints=self.use_gauss_lobatto,
            )
            u2 = canonical_weighted_lgl_quantiles(
                z_ext, w2, val_ext & (w2 > 0.0),
                self.qlev, self.quad_scale, pin_endpoints=self.use_gauss_lobatto,
            )
            inv_rt2 = 1.0 / math.sqrt(2.0)
            b8 = (u1 + u2) * inv_rt2
            b9 = (u1 - u2) * inv_rt2
            return b8, b9


# ---------------------------------------------------------------------------
# Continuous Polygonal Mirror Dyadic Haar & Concentric Levy Blocks (B10..B13)
# ---------------------------------------------------------------------------

def _carnot_signed_sqrt(area: torch.Tensor, eps: float = LEVY_EPS_DEFAULT) -> torch.Tensor:
    """Smooth odd homogeneous degree-1 Carnot signed-area map: psi(-A) = -psi(A)."""
    return area / torch.sqrt(torch.abs(area) + eps * eps)


carnot_levy_squash = _carnot_signed_sqrt


def _eval_polygonal_curve_at_knots(
    p_iso: torch.Tensor,      # (B, L, 2) FP32
    s_bar: torch.Tensor,      # (B, L)    FP32 in [0, 1]
    valid_mask: torch.Tensor, # (B, L)    bool
    knots_01: torch.Tensor,   # (M_k,)    FP32 in [0, 1]
) -> torch.Tensor:
    """
    Evaluate continuous constant-speed polygonal curve `gamma_T(tau)` at `tau in knots_01`
    in FP32:
      - Exact zero collinear-subdivision error!
      - Exact reversal equivariance: `gamma_{T^rev}(tau) == gamma_T(1 - tau)`!
    Returns `(B, M_k, 2)` in FP32.
    """
    with torch.amp.autocast("cuda", enabled=False):
        pts = p_iso.float()
        sb = s_bar.float()
        B, L, _ = pts.shape
        M_k = int(knots_01.shape[0])

        valid_cnt = valid_mask.sum(dim=1).clamp(min=1)  # (B,)
        pos_idx = torch.arange(L, device=pts.device).unsqueeze(0)
        is_val = pos_idx < valid_cnt.unsqueeze(1)
        # Stable compaction when valid_mask is non-contiguous (e.g. raw uncompacted mask)
        if L > 1 and not bool((is_val == valid_mask).all()):
            sort_key = (~valid_mask).long() * L + pos_idx
            perm = torch.argsort(sort_key, dim=1)
            pts = torch.gather(pts, 1, perm.unsqueeze(-1).expand(B, L, 2))
            sb = torch.gather(sb, 1, perm)

        last_idx = (valid_cnt - 1).view(B, 1, 1).expand(B, 1, 2)
        p_last = torch.gather(pts, 1, last_idx)         # (B, 1, 2)

        pts_pad = torch.where(is_val.unsqueeze(-1), pts, p_last)
        sb_pad = torch.where(is_val, sb.clamp(0.0, 1.0), torch.ones_like(sb))
        sb_pad[:, 0] = 0.0

        if L == 1:
            return pts_pad.expand(B, M_k, 2)

        tau = knots_01.float().view(1, M_k).expand(B, M_k).contiguous()
        hi = torch.searchsorted(sb_pad.contiguous(), tau, right=False).clamp(min=1, max=L - 1)
        lo = hi - 1

        s_lo = torch.gather(sb_pad, 1, lo)
        s_hi = torch.gather(sb_pad, 1, hi)
        p_lo = torch.gather(pts_pad, 1, lo.unsqueeze(-1).expand(B, M_k, 2))
        p_hi = torch.gather(pts_pad, 1, hi.unsqueeze(-1).expand(B, M_k, 2))

        alpha = ((tau - s_lo) / (s_hi - s_lo).clamp(min=1e-12)).clamp(0.0, 1.0).unsqueeze(-1)
        out = (1.0 - alpha) * p_lo + alpha * p_hi
        single_pt = valid_cnt <= 1
        if bool(single_pt.any()):
            out = torch.where(single_pt.view(B, 1, 1), pts_pad[:, 0:1, :].expand(B, M_k, 2), out)
        return out


def _continuous_clipped_levy_areas(
    p_iso: torch.Tensor,      # (B, L, 2) FP32
    s_bar: torch.Tensor,      # (B, L)    FP32 in [0, 1]
    valid_mask: torch.Tensor, # (B, L)    bool
    win_lo: torch.Tensor,     # (W,)      FP32
    win_hi: torch.Tensor,     # (W,)      FP32
) -> torch.Tensor:
    """
    Exact continuous Green's-theorem signed Levy area on polygonal subcurves
    `gamma_T([win_lo[w], win_hi[w]])` via exact parameter-clamped segments!
    Zero collinear-subdivision error and exact orientation-reversal parity.
    Returns Carnot-squashed areas of shape `(B, W)` in FP32.
    """
    with torch.amp.autocast("cuda", enabled=False):
        pts = p_iso.float()
        sb = s_bar.float()
        B, L, _ = pts.shape
        W = int(win_lo.shape[0])
        if L < 2 or W == 0:
            return torch.zeros((B, W), dtype=torch.float32, device=pts.device)

        # Endpoints gamma_T(win_lo) and gamma_T(win_hi) for exact reversal-invariant midpoint
        end_knots = torch.cat([win_lo.float(), win_hi.float()], dim=0)  # (2W,)
        end_pts = _eval_polygonal_curve_at_knots(pts, sb, valid_mask, end_knots)
        gamma_lo = end_pts[:, :W, :]   # (B, W, 2)
        gamma_hi = end_pts[:, W:, :]   # (B, W, 2)
        mid = 0.5 * (gamma_lo + gamma_hi)  # (B, W, 2)

        edge_valid = (valid_mask[:, :-1] & valid_mask[:, 1:]).unsqueeze(1)  # (B, 1, L-1)
        s0 = sb[:, :-1].unsqueeze(1)    # (B, 1, L-1)
        s1 = sb[:, 1:].unsqueeze(1)     # (B, 1, L-1)
        ds = (s1 - s0).clamp(min=1e-12)

        a = win_lo.float().view(1, W, 1)
        b = win_hi.float().view(1, W, 1)
        u0 = ((a - s0) / ds).clamp(0.0, 1.0)
        u1 = ((b - s0) / ds).clamp(0.0, 1.0)

        p0_e = pts[:, :-1, :].unsqueeze(1)  # (B, 1, L-1, 2)
        dp_e = (pts[:, 1:, :] - pts[:, :-1, :]).unsqueeze(1)
        q0 = p0_e + u0.unsqueeze(-1) * dp_e  # (B, W, L-1, 2)
        q1 = p0_e + u1.unsqueeze(-1) * dp_e
        dq = (q1 - q0) * edge_valid.unsqueeze(-1).float()
        q_avg_rel = 0.5 * (q0 + q1) - mid.unsqueeze(2)

        cross = 0.5 * (q_avg_rel[..., 0] * dq[..., 1] - q_avg_rel[..., 1] * dq[..., 0])
        # Symmetrize summation order across edges so forward & reversed edges match to ~1e-16
        area = 0.5 * (cross.sum(dim=-1) + torch.flip(cross, dims=[-1]).sum(dim=-1))
        return _carnot_signed_sqrt(area)


class MirrorDyadicHaarBlocks(nn.Module):
    """
    Width-parametric continuous polygonal mirror dyadic Haar & concentric Carnot Levy blocks:
      - B10 (`d_sub` dims, +1 EVEN):
          `4*d_sub - 1` strictly even features (mirror dyadic increment differences
          `(Delta_m - Delta_{2K-1-m})/sqrt(2)` for `m = 0 .. 2*d_sub - 2` [4*d_sub - 2 dims]
          + mirror half-Levy difference `(psi(A_[0,0.5]) - psi(A_[0.5,1]))/sqrt(2)` [1 dim])
          projected via bias-free `StiefelFrame(4*d_sub - 1, d_sub)`.
      - B11, B12, B13 (`3 * d_sub` dims, -1 ODD):
          `5*d_sub - 1` strictly odd features (mirror dyadic increment sums
          `(Delta_m + Delta_{2K-1-m})/sqrt(2)` for `m = 0 .. 2*d_sub - 1` [4*d_sub dims]
          + concentric signed Carnot Levy areas on `[a_r, 1 - a_r]` (`r = 0 .. d_sub - 3`)
          + mirror half-Levy sum `(psi(A_[0,0.5]) + psi(A_[0.5,1]))/sqrt(2)` [d_sub - 1 dims])
          projected via bias-free `StiefelFrame(5*d_sub - 1, 3*d_sub)`.
    """

    def __init__(self, d_sub: int = 8, use_qr: bool = True, v3_mode: bool = False):
        super().__init__()
        self.d_sub = int(d_sub)
        self.v3_mode = bool(v3_mode)
        self.k_dyad = 2 * self.d_sub  # 2 * K_dyad = 4 * d_sub dyadic sub-intervals
        n_knots = 2 * self.k_dyad + 1
        knots_np = np.linspace(0.0, 1.0, n_knots, dtype=np.float64)
        knots_np = 0.5 * (knots_np + (1.0 - knots_np[::-1]))
        knots_np[0] = 0.0
        knots_np[-1] = 1.0
        self.register_buffer("dyad_knots", torch.tensor(knots_np, dtype=torch.float32), persistent=False)

        # Concentric windows [a_r, 1 - a_r] (r = 0 .. d_sub - 3) + half windows [0, 0.5], [0.5, 1.0]
        n_conc = max(1, self.d_sub - 2)
        conc_lo = [0.4 * r / float(max(n_conc, 1)) for r in range(n_conc)]
        conc_hi = [1.0 - lo for lo in conc_lo]
        win_lo = conc_lo + [0.0, 0.5]
        win_hi = conc_hi + [0.5, 1.0]
        self.n_conc = n_conc
        self.register_buffer("levy_win_lo", torch.tensor(win_lo, dtype=torch.float32), persistent=False)
        self.register_buffer("levy_win_hi", torch.tensor(win_hi, dtype=torch.float32), persistent=False)

        self.even_in_dim = 4 * self.d_sub - 1
        self.odd_in_dim = 5 * self.d_sub - 1
        self.proj_b10_even = StiefelFrame(self.even_in_dim, self.d_sub, use_qr=use_qr)
        self.proj_b11_13_odd = StiefelFrame(self.odd_in_dim, 3 * self.d_sub, use_qr=use_qr)
        if self.v3_mode:
            # Zero-initialized unconstrained linear residuals on exact parameterization-invariant
            # Haar + Carnot Levy signatures (unlocks heterogeneous 1st/2nd-order singular-value
            # scaling while preserving exact Z_2 parity, subdivision & duplication invariance).
            self.res_b10_even: Optional[nn.Linear] = nn.Linear(self.even_in_dim, self.d_sub, bias=False)
            self.res_b11_13_odd: Optional[nn.Linear] = nn.Linear(self.odd_in_dim, 3 * self.d_sub, bias=False)
            nn.init.zeros_(self.res_b10_even.weight)
            nn.init.zeros_(self.res_b11_13_odd.weight)
        else:
            self.res_b10_even = None
            self.res_b11_13_odd = None

    def forward(
        self,
        p_iso: torch.Tensor,      # (B, L, 2)
        s_bar: torch.Tensor,      # (B, L)
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            gamma = _eval_polygonal_curve_at_knots(p_iso, s_bar, valid_mask, self.dyad_knots)
            # Dyadic increments Delta_m in R^2 for m = 0 .. 2*K_dyad - 1
            deltas = gamma[:, 1:, :] - gamma[:, :-1, :]  # (B, 2*K_dyad, 2)
            K = self.k_dyad
            d_left = deltas[:, :K, :]                             # (B, K, 2)
            d_right = torch.flip(deltas[:, K:, :], dims=[1])      # (B, K, 2): Delta_{2K - 1 - m}

            inv_rt2 = 1.0 / math.sqrt(2.0)
            # Mirror differences (+1 EVEN): under T^rev, (d_left, d_right) -> (-d_right, -d_left)
            # -> (-d_right - (-d_left)) = +(d_left - d_right)!
            haar_even = (d_left - d_right) * inv_rt2              # (B, 2*d_sub, 2)
            # Mirror sums (-1 ODD): (-d_right + (-d_left)) = -(d_left + d_right)!
            haar_odd = (d_left + d_right) * inv_rt2               # (B, 2*d_sub, 2)

            levy_all = _continuous_clipped_levy_areas(
                p_iso, s_bar, valid_mask, self.levy_win_lo, self.levy_win_hi
            )
            levy_conc = levy_all[:, :self.n_conc]                 # (B, d_sub - 2) -1 ODD
            levy_h1 = levy_all[:, self.n_conc:self.n_conc + 1]
            levy_h2 = levy_all[:, self.n_conc + 1:self.n_conc + 2]
            # Under T^rev: (A_[0,0.5], A_[0.5,1]) -> (-A_[0.5,1], -A_[0,0.5])
            # -> difference is +1 EVEN, sum is -1 ODD!
            levy_half_even = (levy_h1 - levy_h2) * inv_rt2        # (B, 1) +1 EVEN
            levy_half_odd = (levy_h1 + levy_h2) * inv_rt2         # (B, 1) -1 ODD

            even_feats = torch.cat([
                haar_even[:, :2 * self.d_sub - 1, :].reshape(p_iso.shape[0], 4 * self.d_sub - 2),
                levy_half_even,
            ], dim=-1)  # (B, 4*d_sub - 1)

            odd_feats = torch.cat([
                haar_odd.reshape(p_iso.shape[0], 4 * self.d_sub),
                levy_conc,
                levy_half_odd,
            ], dim=-1)  # (B, 5*d_sub - 1)

            b10 = self.proj_b10_even(even_feats)
            b11_13 = self.proj_b11_13_odd(odd_feats)
            if self.res_b10_even is not None:
                b10 = b10 + self.res_b10_even(even_feats)
            if self.res_b11_13_odd is not None:
                b11_13 = b11_13 + self.res_b11_13_odd(odd_feats)
            b11, b12, b13 = b11_13.split(self.d_sub, dim=-1)
            return b10, b11, b12, b13


# ---------------------------------------------------------------------------
# Full 16-Block Width-Parametric TrajMIQ Head + Hard-Masked MeasureGateBank
# ---------------------------------------------------------------------------

def _softplus_inv(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def _damped_rmsnorm(x: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """
    Bias-free Z_2-equivariant damped RMSNorm: x / sqrt(mean(x^2) + tau^2).
    Guarantees _damped_rmsnorm(-x) == -_damped_rmsnorm(x) bit-identically in IEEE-754
    and maps 0 -> 0 smoothly on palindromic trajectories (denominator >= tau).
    """
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + (tau * tau))


class TrajMIQHead(nn.Module):
    """
    Constructs `D = 16 * d_sub` (`D in {64, 128, 256, 512}`, default `D = 128`) as
    16 contiguous blocks in FP32 with ZERO post-hoc dense bottleneck and ZERO L2
    sphere normalization.
    """

    def __init__(
        self,
        d_model: int = 256,
        d_set: int = 128,
        embed_dim: int = 128,
        r_clip: float = R_CLIP_DEFAULT,
        l0_scale: float = 50.0,
        l_arc0_scale: float = 1.0,
        coord_only: bool = True,
        use_stiefel_qr: bool = True,
        use_gauss_lobatto: bool = True,
        zero_dyadic_blocks: bool = False,
        zero_mass_blocks: bool = False,
        posthoc_dense_ablation: bool = False,
        v3_mode: bool = False,
    ):
        super().__init__()
        if v3_mode:
            assert embed_dim in VALID_EMBED_DIMS, (
                f"TrajMIQ v3 embed_dim ({embed_dim}) must be in {VALID_EMBED_DIMS}"
            )
        else:
            assert embed_dim in VALID_EMBED_DIMS or (embed_dim % 16 == 0 and embed_dim >= 64), (
                f"embed_dim ({embed_dim}) must be a multiple of 16 >= 64"
            )
        self.d_model = int(d_model)
        self.d_set = int(d_set)
        self.embed_dim = int(embed_dim)
        self.n_blocks = NUM_HEAD_BLOCKS
        self.d_sub = self.embed_dim // NUM_HEAD_BLOCKS
        self.r_clip = float(r_clip)
        self.l0_scale = float(max(l0_scale, 1e-6))
        self.l_arc0_scale = float(max(l_arc0_scale, 1e-6))
        self.coord_only = bool(coord_only)
        self.use_stiefel_qr = bool(use_stiefel_qr)
        self.use_gauss_lobatto = bool(use_gauss_lobatto)
        self.zero_dyadic_blocks = bool(zero_dyadic_blocks)
        self.zero_mass_blocks = bool(zero_mass_blocks)
        self.v3_mode = bool(v3_mode)
        self.posthoc_dense = nn.Linear(embed_dim, embed_dim) if posthoc_dense_ablation else None

        Q = self.d_sub  # Q = d_sub in {4, 8, 16, 32}

        # B0, B1 (+1 EVEN): Raw coordinate x/y LGL quantiles + pinned pre-compaction raw_mbr_iso
        if use_gauss_lobatto:
            q_np, w_np = legendre_gauss_lobatto_01(Q)
        else:
            q_np = (np.arange(Q, dtype=np.float64) + 0.5) / float(Q)
            w_np = np.full(Q, 1.0 / float(Q), dtype=np.float64)
        self.register_buffer("b01_qlev", torch.tensor(q_np, dtype=torch.float32), persistent=True)
        self.register_buffer("b01_quad_scale", torch.tensor(np.sqrt(w_np), dtype=torch.float32), persistent=True)

        if self.v3_mode:
            # TrajMIQ v3 Z_2 x R_{>0} Pure-Grade Multi-Slice Product-Subspace Lattice:
            b25_in = self.d_set + 4
            b25_slices = Q if (b25_in >= Q and Q >= 4) else 4
            b25_quant = (4 * Q) // b25_slices
            self.ot_set_b2_b5 = StiefelGaussLobattoQuantile(
                d_in=b25_in,
                n_slices=b25_slices,
                n_quantiles=b25_quant,
                use_qr=use_stiefel_qr,
                use_gauss_lobatto=use_gauss_lobatto,
            )

            b67_in = 2 * self.d_model + 2
            b67_slices = max(2, Q // 2) if (2 * self.d_model + 2 >= max(2, Q // 2)) else 2
            b67_quant = (2 * Q) // b67_slices
            self.ot_seq_b6_b7 = StiefelGaussLobattoQuantile(
                d_in=b67_in,
                n_slices=b67_slices,
                n_quantiles=b67_quant,
                use_qr=use_stiefel_qr,
                use_gauss_lobatto=use_gauss_lobatto,
            )

            b89_slices = max(1, Q // 4)
            b89_quant = Q // b89_slices
            self.half_pair_b8_b9 = HalfCurveSymmetricQuantilePair(
                d_in=self.d_set + self.d_model + 2,
                n_quantiles=b89_quant,
                n_slices=b89_slices,
                use_qr=use_stiefel_qr,
                use_gauss_lobatto=use_gauss_lobatto,
            )
            # 8 dyadic arc-length window centers tau_k = (k + 0.5) / 8 (exact IEEE-754 dyadic: 1 - tau_k == tau_{7-k})
            self.register_buffer(
                "cg_win_tau",
                (torch.arange(8, dtype=torch.float32) + 0.5) / 8.0,
                persistent=True,
            )
            self.b7_cg_even_frame = StiefelFrame(8 * self.d_model, Q, use_qr=use_stiefel_qr)
            self.b8_even_frame = StiefelFrame(3 * self.d_model + 2 + 8 * self.d_model, Q, use_qr=use_stiefel_qr)
            self.b9_odd_frame = StiefelFrame(2 * self.d_model + 8 * self.d_model, Q, use_qr=use_stiefel_qr)
            self.raw_p_b14 = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            # B2..B5 (+1 EVEN): St(d_set + 3, 4) x Q LGL quantiles = 4 * d_sub
            self.ot_set_b2_b5 = StiefelGaussLobattoQuantile(
                d_in=self.d_set + 3,
                n_slices=4,
                n_quantiles=Q,
                use_qr=use_stiefel_qr,
                use_gauss_lobatto=use_gauss_lobatto,
            )

            # B6..B7 (SEQUENTIAL): St(d_model + 2, 2) x Q LGL quantiles = 2 * d_sub
            self.ot_seq_b6_b7 = StiefelGaussLobattoQuantile(
                d_in=self.d_model + 2,
                n_slices=2,
                n_quantiles=Q,
                use_qr=use_stiefel_qr,
                use_gauss_lobatto=use_gauss_lobatto,
            )

            # B8 (+1 EVEN) & B9 (-1 ODD): Shared St(d_set + 2, 1) continuous half-curve LGL quantiles
            self.half_pair_b8_b9 = HalfCurveSymmetricQuantilePair(
                d_in=self.d_set + 2,
                n_quantiles=Q,
                n_slices=1,
                use_qr=use_stiefel_qr,
                use_gauss_lobatto=use_gauss_lobatto,
            )
            self.b7_cg_even_frame = None
            self.b8_even_frame = None
            self.b9_odd_frame = None
            self.raw_p_b14 = None

        # B10 (+1 EVEN) & B11..B13 (-1 ODD): Mirror dyadic Haar + concentric Carnot Levy
        self.dyadic_b10_b13 = MirrorDyadicHaarBlocks(
            d_sub=Q, use_qr=use_stiefel_qr, v3_mode=self.v3_mode
        )

        # B14 (EXTENSIVE): Explicit extensive channels + (L_raw / L_0)^p * f_res(h_cls)
        self.b14_explicit_dim = 5 if Q >= 8 else 3
        self.b14_res_dim = Q - self.b14_explicit_dim
        b14_beta_init = _softplus_inv(0.08) if self.v3_mode else _softplus_inv(0.35)
        self.raw_beta_b14 = nn.Parameter(
            torch.full((self.b14_explicit_dim,), b14_beta_init, dtype=torch.float32)
        )
        self.b14_res_mlp = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, self.b14_res_dim),
        )
        nn.init.normal_(self.b14_res_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.b14_res_mlp[-1].bias)

        # B15: Pure (-1, 0) ODD in v3_mode; SEQUENTIAL in v2.6
        self.b15_has_endpt_skip = Q >= 8
        if self.v3_mode:
            b15_extra = (2 + (0 if self.coord_only else 1)) if self.b15_has_endpt_skip else 0
            b15_in = 3 * self.d_model + b15_extra + 8 * self.d_model
        else:
            b15_extra = 0
            b15_in = 3 * self.d_model + (4 if self.b15_has_endpt_skip else 0)
        self.b15_frame = StiefelFrame(b15_in, Q, use_qr=use_stiefel_qr)

        if self.v3_mode:
            # Zero-initialized unconstrained Z_2-equivariant neural residuals into B6..B8 (+1 even)
            # and B9, B15 (-1 odd): unlocks full multi-scale neural metric capacity in Stage-2
            # without disturbing pretrained Stage-1 initialization (0.0 at step 0) or Z_2 parity.
            even_res_in = 3 * self.d_model + self.d_set + 2 + 8 * self.d_model
            odd_res_in = 5 * self.d_model + b15_extra + 8 * self.d_model
            self.neural_even_res: Optional[nn.Linear] = nn.Linear(even_res_in, 3 * Q, bias=False)
            self.neural_odd_res: Optional[nn.Linear] = nn.Linear(odd_res_in, 2 * Q, bias=False)
            nn.init.zeros_(self.neural_even_res.weight)
            nn.init.zeros_(self.neural_odd_res.weight)
        else:
            self.neural_even_res = None
            self.neural_odd_res = None

        if self.v3_mode:
            # Exact Subspace Spectral Factorization O_b^T diag(sigma_b) U_b^T across B2..B13, B15:
            #   - sigma_b = softplus(raw_psi_scale[b]) in R_{>0}^Q gives unconstrained positive
            #     singular values during both Stage-1 and Stage-2 (1D -> weight_decay=0.0).
            #   - O_b in O(Q) (gauge_frames[b]) rotates unequal principal variances across the Q
            #     PQ subquantizer coordinates (minimizing PQ distortion by AM-GM without cross-block mixing).
            #   - B0, B1 stay un-rotated for exact Theorem 1(ii) MBR coordinates; B14 stays un-rotated for ch 2 masking.
            self.gauge_block_ids: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15)
            self.raw_psi_scale = nn.ParameterDict({
                str(gb): nn.Parameter(torch.full((Q,), _softplus_inv(1.0), dtype=torch.float32))
                for gb in self.gauge_block_ids
            })
            self.gauge_frames = nn.ModuleDict()
            for gb in self.gauge_block_ids:
                gf = StiefelFrame(Q, Q, use_qr=use_stiefel_qr)
                with torch.no_grad():
                    nn.init.eye_(gf.u_raw)
                self.gauge_frames[str(gb)] = gf
        else:
            self.gauge_block_ids = ()
            self.raw_psi_scale = None
            self.gauge_frames = None

    def stiefel_modules(self) -> List[StiefelFrame]:
        return [m for m in self.modules() if isinstance(m, StiefelFrame)]

    @torch.no_grad()
    def retract_all_stiefel(self) -> None:
        for m in self.stiefel_modules():
            m.retract_inplace()

    @torch.no_grad()
    def max_stiefel_ortho_error(self) -> float:
        errs = [m.ortho_error() for m in self.stiefel_modules()]
        return max(errs) if errs else 0.0

    def compute_b14_residual(self, h_cls: torch.Tensor) -> torch.Tensor:
        """Normalized learned residual `f_res(h_cls)` before `(L_raw / L_0)` extensive scaling."""
        with torch.amp.autocast("cuda", enabled=False):
            return 0.15 * self.b14_res_mlp(h_cls.float())

    def forward_blocks(
        self,
        backbone_out: Dict[str, torch.Tensor],
        ch3: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        p_iso: Optional[torch.Tensor] = None,
        m_trap: Optional[torch.Tensor] = None,
        raw_mbr_iso: Optional[torch.Tensor] = None,
        raw_b14: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Return list of M = 16 tensors, each of shape `(B, d_sub)` in FP32."""
        with torch.amp.autocast("cuda", enabled=False):
            h_seq = backbone_out["h_seq"].float()
            h_set = backbone_out["h_set"].float()
            h_cls = backbone_out["h_cls"].float()
            h_endpt = backbone_out["h_endpt"].float()
            h_stats = backbone_out["h_stats"].float()

            p_raw = (
                p_iso.float()
                if p_iso is not None
                else backbone_out.get("p_iso", backbone_out["p_rope"]).float()
            )
            eff_mask = backbone_out.get("vis_mask", mask)
            has_any = eff_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(has_any, eff_mask, mask)

            ch3_f = ch3.float()
            s_bar = (
                backbone_out.get("s_bar_sym", ch3_f[..., 0]).float()
                if self.v3_mode
                else ch3_f[..., 0]
            )
            kappa = ch3_f[..., 3:4] if ch3_f.shape[-1] >= 4 else torch.zeros_like(s_bar).unsqueeze(-1)
            if m_trap is not None:
                weights = m_trap.float()
            else:
                weights = torch.expm1(ch3_f[..., 1].clamp(min=0.0))

            sc = scalars.float()
            B, L, _ = p_raw.shape

            # Exact pre-compaction raw_mbr_iso = [min_x, max_x, min_y, max_y]
            if raw_mbr_iso is not None:
                mbr = raw_mbr_iso.float()
            else:
                mbr = sc[:, 0:4]

            # Blocks B0, B1 (+1 EVEN): Raw x/y LGL quantiles with exact pre-compaction MBR pinned
            ov_min = torch.stack([mbr[:, 0], mbr[:, 2]], dim=-1)  # (B, 2): [min_x, min_y]
            ov_max = torch.stack([mbr[:, 1], mbr[:, 3]], dim=-1)  # (B, 2): [max_x, max_y]
            b01 = canonical_weighted_lgl_quantiles(
                proj=p_raw,
                weights=weights,
                valid_mask=eff_mask,
                qlev=self.b01_qlev,
                quad_scale=self.b01_quad_scale,
                pin_endpoints=self.use_gauss_lobatto,
                endpoint_minmax_override=(ov_min, ov_max) if self.use_gauss_lobatto else None,
            )
            b0, b1 = b01.split(self.d_sub, dim=-1)

            p_asinh = torch.asinh(p_raw / max(self.r_clip, 1e-6))

            # Endpoint skips (reused across B8/B15 in v3_mode and B15 in v2.6)
            pos_ep = torch.arange(L, device=p_raw.device).unsqueeze(0)
            has_any_ep = eff_mask.any(dim=1, keepdim=True)
            first_i = torch.where(eff_mask, pos_ep, L).amin(dim=1)
            first_i = torch.where(has_any_ep.squeeze(1), first_i, torch.zeros_like(first_i))
            last_pos = torch.where(eff_mask, pos_ep, -1).amax(dim=1).clamp(min=0)
            p0 = torch.gather(p_raw, 1, first_i.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)
            p_end = torch.gather(p_raw, 1, last_pos.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)
            ep_sum = torch.asinh((p0 + p_end) / max(self.r_clip, 1e-6))
            ep_diff = torch.asinh((p_end - p0) / max(self.r_clip, 1e-6))

            if self.v3_mode:
                h_seq_even = backbone_out.get("h_seq_even", h_seq).float()
                h_seq_odd = backbone_out.get("h_seq_odd", torch.zeros_like(h_seq)).float()
                h_cls_even = backbone_out.get("h_cls_even", h_cls).float()
                h_cls_odd = backbone_out.get("h_cls_odd", torch.zeros_like(h_cls)).float()
                h_endpt_even = backbone_out.get("h_endpt_even", h_endpt).float()
                h_endpt_odd = backbone_out.get("h_endpt_odd", torch.zeros_like(h_endpt)).float()
                h_stats_even = backbone_out.get("h_stats_even", h_stats).float()
                h_stats_odd = backbone_out.get("h_stats_odd", torch.zeros_like(h_stats)).float()

                # Blocks B2..B5 ((+1, 0) EVEN INTENSIVE): Multi-slice LGL quantiles
                p_rad = torch.linalg.vector_norm(p_asinh, dim=-1, keepdim=True)
                z_set = torch.cat([h_set, p_asinh, kappa, p_rad], dim=-1)
                b2_5 = self.ot_set_b2_b5(z_set, weights, eff_mask)
                b2, b3, b4, b5 = b2_5.split(self.d_sub, dim=-1)

                # Blocks B6..B7 ((+1, 0) EVEN INTENSIVE): Even sequential Transformer LGL quantiles
                h_cls_bcast = h_cls_even.unsqueeze(1).expand(B, L, self.d_model) * eff_mask.unsqueeze(-1).float()
                z_seq = torch.cat([h_seq_even, h_cls_bcast, p_asinh], dim=-1)
                b6_7 = self.ot_seq_b6_b7(z_seq, weights, eff_mask)
                b6, b7 = b6_7.split(self.d_sub, dim=-1)

                # Blocks B8 ((+1, 0) EVEN) & B9 ((-1, 0) ODD): Multi-slice half-curve + Z_2 Clebsch-Gordan sequence pooling
                z_b89 = torch.cat([h_set, h_seq_even, p_asinh], dim=-1)
                b8_hc, b9_hc = self.half_pair_b8_b9(z_b89, s_bar, eff_mask)

                lengths_v = eff_mask.sum(dim=1)  # (B,)
                rev_v = torch.where(
                    eff_mask,
                    (lengths_v.unsqueeze(1) - 1 - pos_ep).clamp(min=0),
                    pos_ep,
                )
                w_val = (weights * eff_mask.float()).clamp(min=0.0)
                w_sum = 0.5 * (w_val.sum(dim=1, keepdim=True) + torch.gather(w_val, 1, rev_v).sum(dim=1, keepdim=True))
                cnt_f = lengths_v.float().clamp(min=1.0).unsqueeze(1)
                w_norm = torch.where(w_sum > 1e-12, w_val / w_sum.clamp(min=1e-12), eff_mask.float() / cnt_f)

                has_l2 = (lengths_v >= 2).float().unsqueeze(1)  # (B, 1)
                idx_dm = rev_v.unsqueeze(-1).expand(B, L, self.d_model)

                # 8-window dyadic arc-length Z_2 Clebsch-Gordan sequence decomposition:
                #   (+1) EVEN = ((+1)x(+1)) (+) ((-1)x(-1)) -> (U_m + U_{7-m})/sqrt(2), (V_m - V_{7-m})/sqrt(2)
                #   (-1) ODD  = ((+1)x(-1)) (+) ((-1)x(+1)) -> (U_m - U_{7-m})/sqrt(2), (V_m + V_{7-m})/sqrt(2)
                tau_8 = self.cg_win_tau.view(1, 1, 8)
                diff_w8 = (s_bar.unsqueeze(-1) - tau_8) / 0.14
                raw_w8 = torch.exp(-0.5 * diff_w8.square()) * w_norm.unsqueeze(-1)  # (B, L, 8)
                idx_w8 = rev_v.unsqueeze(-1).expand(B, L, 8)
                raw_w8_rev = torch.gather(raw_w8, 1, idx_w8)
                z_w8 = 0.5 * (raw_w8.sum(dim=1, keepdim=True) + raw_w8_rev.sum(dim=1, keepdim=True))
                w8 = torch.where(z_w8 > 1e-12, raw_w8 / z_w8.clamp(min=1e-12), w_norm.unsqueeze(-1))  # (B, L, 8)
                w8_rev = torch.gather(w8, 1, idx_w8)

                h_seq_even_rev = torch.gather(h_seq_even, 1, idx_dm)
                h_seq_odd_rev = torch.gather(h_seq_odd, 1, idx_dm)
                w8_t = w8.transpose(1, 2).contiguous()          # (B, 8, L)
                w8_rev_t = w8_rev.transpose(1, 2).contiguous()  # (B, 8, L)
                # Palindrome-symmetrized GEMM eliminates float32 associativity drift under reversal!
                u_win = 0.5 * (torch.bmm(w8_t, h_seq_even) + torch.bmm(w8_rev_t, h_seq_even_rev))  # (B, 8, d_model)
                v_win = 0.5 * (torch.bmm(w8_t, h_seq_odd) + torch.bmm(w8_rev_t, h_seq_odd_rev))    # (B, 8, d_model)

                inv_rt2 = 0.7071067811865475
                inv_rt8 = 0.35355339059327373
                has_l2_3d = has_l2.unsqueeze(-1)  # (B, 1, 1)
                u_lo, u_hi = u_win[:, :4, :], u_win[:, 4:, :].flip(dims=[1])
                v_lo, v_hi = v_win[:, :4, :], v_win[:, 4:, :].flip(dims=[1])

                # Z_2 direct-sum decomposition of 8-window arc-length representation into +1 even / -1 odd subspaces
                z_cg_even = inv_rt8 * torch.cat(
                    [(u_lo + u_hi) * inv_rt2, has_l2_3d * (v_lo - v_hi) * inv_rt2], dim=-1
                ).reshape(B, 8 * self.d_model)
                z_cg_odd = inv_rt8 * torch.cat(
                    [has_l2_3d * (u_lo - u_hi) * inv_rt2, (v_lo + v_hi) * inv_rt2], dim=-1
                ).reshape(B, 8 * self.d_model)

                if self.b7_cg_even_frame is not None:
                    b7 = 0.85 * (b7 + 0.18 * self.b7_cg_even_frame(_damped_rmsnorm(z_cg_even)))

                b8_glob_in = torch.cat([h_cls_even, h_endpt_even, h_stats_even, ep_sum, z_cg_even], dim=-1)
                b8 = b8_hc + 0.18 * self.b8_even_frame(_damped_rmsnorm(b8_glob_in))

                term_odd = h_seq_odd * w_norm.unsqueeze(-1)
                term_anti = ((2.0 * s_bar - 1.0) * w_norm).unsqueeze(-1) * h_seq_even
                term_set = h_set * w_norm.unsqueeze(-1)
                idx_ds = rev_v.unsqueeze(-1).expand(B, L, self.d_set)
                # Palindrome-symmetrized summation eliminates float32 associativity drift under reversal
                mean_seq_odd = 0.5 * (term_odd.sum(dim=1) + torch.gather(term_odd, 1, idx_dm).sum(dim=1))
                antisym_seq_even = has_l2 * 0.5 * (term_anti.sum(dim=1) + torch.gather(term_anti, 1, idx_dm).sum(dim=1))
                mean_h_set = 0.5 * (term_set.sum(dim=1) + torch.gather(term_set, 1, idx_ds).sum(dim=1))
                b9_odd_in = torch.cat([mean_seq_odd, antisym_seq_even, z_cg_odd], dim=-1)
                b9 = b9_hc + 0.18 * self.b9_odd_frame(_damped_rmsnorm(b9_odd_in))

                if self.neural_even_res is not None:
                    even_res_vec = torch.cat(
                        [h_cls_even, h_endpt_even, h_stats_even, mean_h_set, ep_sum, z_cg_even], dim=-1
                    )
                    r6, r7, r8 = (
                        0.20 * self.neural_even_res(_damped_rmsnorm(even_res_vec))
                    ).split(self.d_sub, dim=-1)
                    b6 = b6 + r6
                    b7 = b7 + r7
                    b8 = b8 + r8
            else:
                # Blocks B2..B5 (+1 EVEN): St(d_set + 3, 4) LGL quantiles
                z_set = torch.cat([h_set, p_asinh, kappa], dim=-1)
                b2_5 = self.ot_set_b2_b5(z_set, weights, eff_mask)
                b2, b3, b4, b5 = b2_5.split(self.d_sub, dim=-1)

                # Blocks B6..B7 (SEQUENTIAL): St(d_model + 2, 2) LGL quantiles
                z_seq = torch.cat([h_seq, p_asinh], dim=-1)
                b6_7 = self.ot_seq_b6_b7(z_seq, weights, eff_mask)
                b6, b7 = b6_7.split(self.d_sub, dim=-1)

                # Blocks B8 (+1 EVEN) & B9 (-1 ODD): Continuous half-curve LGL quantiles
                z_b89 = torch.cat([h_set, p_asinh], dim=-1)
                b8, b9 = self.half_pair_b8_b9(z_b89, s_bar, eff_mask)

            # Blocks B10 (+1 EVEN) & B11..B13 (-1 ODD): Continuous mirror dyadic Haar + Levy
            if self.zero_dyadic_blocks:
                z_blk = torch.zeros_like(b0)
                b10, b11, b12, b13 = z_blk, z_blk, z_blk, z_blk
            else:
                b10, b11, b12, b13 = self.dyadic_b10_b13(p_raw, s_bar, eff_mask)

            # Block B14 ((+1, ext) EVEN EXTENSIVE in v3_mode):
            if self.zero_mass_blocks:
                b14 = torch.zeros_like(b0)
            else:
                if raw_b14 is not None:
                    b14_in = raw_b14.float()
                else:
                    l_r = torch.expm1(sc[:, 4].clamp(min=0.0)) / self.l0_scale
                    l_a = torch.expm1(sc[:, 5].clamp(min=0.0)) / self.l_arc0_scale
                    b14_in = torch.stack([l_r, l_a, sc[:, 6], sc[:, 21], sc[:, 7], sc[:, 8]], dim=-1)

                betas = F.softplus(self.raw_beta_b14)
                l_ratio = b14_in[:, 0:1].clamp(min=0.0)       # L_raw / L_0
                arc_ratio = b14_in[:, 1:2].clamp(min=0.0)     # L_arc / L_arc_0
                pot_ratio = b14_in[:, 2:3] if self.coord_only else b14_in[:, 3:4]

                if self.v3_mode:
                    # TrajSWAP-inspired smooth logarithmic extensive tempering: strictly monotonic
                    # under duplicate-point scaling (preserving Z_2 = +1 and R_>0 > 0 grading)
                    # while preventing heavy-tailed length / inter-city coordinate blow-up in
                    # Euclidean distance and 16-byte PQ16 codebooks on GeoLife/T-Drive DTW & ERP.
                    kappa = 0.50 + 1.50 * torch.sigmoid(self.raw_p_b14)
                    inv_k = 1.0 / kappa
                    l_ext = torch.log1p(kappa * l_ratio.clamp(min=0.0)) * inv_k
                    arc_ext = torch.log1p(kappa * arc_ratio.clamp(min=0.0)) * inv_k
                    pot_ext = torch.asinh(kappa * pot_ratio.clamp(min=-1e4, max=1e6)) * inv_k
                    if self.d_sub >= 8:
                        mean_bounded = 2.0 * torch.asinh(0.5 * b14_in[:, 4:6])
                        mom_xy = 0.5 * torch.log1p(0.5 * (l_ratio + arc_ratio).clamp(min=0.0)) * mean_bounded
                        exp_vec = torch.cat([l_ext, arc_ext, pot_ext, mom_xy], dim=-1) * betas.unsqueeze(0)
                    else:
                        exp_vec = torch.cat([l_ext, arc_ext, pot_ext], dim=-1) * betas.unsqueeze(0)
                    h_cls_b14 = backbone_out.get("h_cls_even", h_cls).float()
                    f_res = self.compute_b14_residual(h_cls_b14)
                    res_gain = 0.50 + 0.50 * torch.tanh(0.5 * l_ext)
                    b14 = torch.cat([exp_vec, res_gain * f_res], dim=-1)
                else:
                    if self.d_sub >= 8:
                        mom_xy = l_ratio * b14_in[:, 4:6]         # (L_raw / L_0) * mean_p_iso
                        exp_vec = torch.cat([l_ratio, arc_ratio, pot_ratio, mom_xy], dim=-1) * betas.unsqueeze(0)
                    else:
                        exp_vec = torch.cat([l_ratio, arc_ratio, pot_ratio], dim=-1) * betas.unsqueeze(0)
                    f_res = self.compute_b14_residual(h_cls)
                    b14 = torch.cat([exp_vec, l_ratio * f_res], dim=-1)

            # Block B15: Pure (-1, 0) ODD in v3_mode; SEQUENTIAL in v2.6
            if self.v3_mode:
                h_cls_odd = backbone_out.get("h_cls_odd", torch.zeros_like(h_cls)).float()
                h_endpt_odd = backbone_out.get("h_endpt_odd", torch.zeros_like(h_endpt)).float()
                h_stats_odd = backbone_out.get("h_stats_odd", torch.zeros_like(h_stats)).float()
                if self.b15_has_endpt_skip:
                    if self.coord_only:
                        b15_in = torch.cat([h_cls_odd, h_endpt_odd, h_stats_odd, ep_diff, z_cg_odd], dim=-1)
                    else:
                        gap_diff = sc[:, 23:24] - sc[:, 22:23]
                        b15_in = torch.cat([h_cls_odd, h_endpt_odd, h_stats_odd, ep_diff, gap_diff, z_cg_odd], dim=-1)
                else:
                    b15_in = torch.cat([h_cls_odd, h_endpt_odd, h_stats_odd, z_cg_odd], dim=-1)
                b15 = 0.20 * self.b15_frame(_damped_rmsnorm(b15_in))
                if self.neural_odd_res is not None:
                    odd_res_vec = torch.cat([mean_seq_odd, antisym_seq_even, b15_in], dim=-1)
                    r9, r15 = (
                        0.20 * self.neural_odd_res(_damped_rmsnorm(odd_res_vec))
                    ).split(self.d_sub, dim=-1)
                    b9 = b9 + r9
                    b15 = b15 + r15
            else:
                if self.b15_has_endpt_skip:
                    b15_in = torch.cat([h_cls, h_endpt, h_stats, ep_sum, ep_diff], dim=-1)
                else:
                    b15_in = torch.cat([h_cls, h_endpt, h_stats], dim=-1)
                b15 = 0.25 * self.b15_frame(b15_in)

            blocks_list = [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15]
            if self.v3_mode and self.gauge_frames is not None:
                for gb in self.gauge_block_ids:
                    zb = blocks_list[gb]
                    if self.raw_psi_scale is not None:
                        zb = zb * F.softplus(self.raw_psi_scale[str(gb)]).unsqueeze(0)
                    blocks_list[gb] = self.gauge_frames[str(gb)](zb)
            return blocks_list

    def forward(
        self,
        backbone_out: Dict[str, torch.Tensor],
        ch3: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        p_iso: Optional[torch.Tensor] = None,
        m_trap: Optional[torch.Tensor] = None,
        raw_mbr_iso: Optional[torch.Tensor] = None,
        raw_b14: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        blocks = self.forward_blocks(
            backbone_out, ch3, scalars, mask,
            p_iso=p_iso, m_trap=m_trap, raw_mbr_iso=raw_mbr_iso, raw_b14=raw_b14,
        )
        emb = torch.cat(blocks, dim=-1)  # (B, D) UNNORMALIZED Euclidean!
        return emb, blocks


class MeasureGateBank(nn.Module):
    """
    Hard non-learned structural binary masks `M_{mu, b, c} in {0, 1}` combined with
    per-measure positive block gates `g_{mu, b} = softplus(theta_{mu, b})` and global
    scale `a_mu = softplus(alpha_mu)`:
      Phi_{mu, b, c}(T) = a_mu * g_{mu, b} * M_{mu, b, c} * Psi_{b, c}(T).

    Guarantees:
      - Hausdorff masks out all non-even blocks `{6, 7, 9, 11..15}` identically ->
        `||Phi_haus(T) - Phi_haus(T^rev)||_2 == 0` identically.
      - DTW masks out `B14` channel 2 (`erp_or_radial_sum`) identically.
      - Preserves a single shared 16-byte PQ16 code per trajectory for `TrajMIQ-Shared`
        Weighted-ADC LUT evaluation across all 4 similarity measures!
    """

    def __init__(
        self,
        n_blocks: int = NUM_HEAD_BLOCKS,
        d_sub: int = 8,
        coord_only: bool = True,
        v3_mode: bool = False,
    ):
        super().__init__()
        self.n_blocks = int(n_blocks)
        self.d_sub = int(d_sub)
        self.coord_only = bool(coord_only)
        self.v3_mode = bool(v3_mode)
        init_val = _softplus_inv(1.0)
        self.raw_block_gates = nn.ParameterDict({
            m: nn.Parameter(torch.full((n_blocks,), init_val, dtype=torch.float32))
            for m in SUPPORTED_METRICS
        })
        self.raw_global_scale = nn.ParameterDict({
            m: nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
            for m in SUPPORTED_METRICS
        })
        if self.v3_mode:
            # Unconstrained non-negative diagonal subspace singular values c_{mu,b,c} = softplus(raw_ch_gates),
            # initialized to exact 1.0 (_softplus_inv(1.0)): pairs with O(d_sub) gauge_frames to form a full
            # per-measure PSD Mahalanobis metric O_b^T diag(w_{m,b})^2 O_b inside each 8-D subspace while
            # remaining 100% diagonal in the shared PQ16 codebook basis!
            ch_init = _softplus_inv(1.0)
            self.raw_ch_gates = nn.ParameterDict({
                m: nn.Parameter(torch.full((n_blocks, d_sub), ch_init, dtype=torch.float32))
                for m in SUPPORTED_METRICS
            })
        else:
            self.raw_ch_gates = None

        mask_table = STRUCTURAL_BLOCK_MASKS_V3 if self.v3_mode else STRUCTURAL_BLOCK_MASKS
        for m in SUPPORTED_METRICS:
            blk_mask_16 = torch.tensor(mask_table[m], dtype=torch.float32)
            ch_mask = blk_mask_16.unsqueeze(-1).expand(n_blocks, d_sub).clone()
            if m == "dtw":
                # B14 channel 2 is radial_sum/L_0 (CoordOnly) or erp_gap_sum/L_0 (Full)
                ch_mask[14, 2] = 0.0
            elif m == "frechet" and not coord_only and not self.v3_mode:
                # In Full v2.6 mode channel 2 is erp_gap_sum/L_0 (in v3_mode all of B14 is 0 on Frechet)
                ch_mask[14, 2] = 0.0
            self.register_buffer(f"mask_{m}", ch_mask, persistent=True)

    def get_channel_mask(self, metric: str) -> torch.Tensor:
        """Return non-learned binary mask `(16, d_sub)` in `{0.0, 1.0}`."""
        return getattr(self, f"mask_{metric.lower()}")

    def get_gates(self, metric: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(g_eff_blocks (16,), a_mu ())` where `g_eff_blocks` includes block binary mask."""
        with torch.amp.autocast("cuda", enabled=False):
            m = metric.lower()
            mask_table = STRUCTURAL_BLOCK_MASKS_V3 if self.v3_mode else STRUCTURAL_BLOCK_MASKS
            blk_m = torch.tensor(
                mask_table[m],
                dtype=torch.float32,
                device=self.raw_block_gates[m].device,
            )
            g = F.softplus(self.raw_block_gates[m].float()) * blk_m  # (16,) >= 0
            a = F.softplus(self.raw_global_scale[m].float())         # () > 0
            return g, a

    def get_effective_channel_weights(self, metric: str) -> torch.Tensor:
        """Return `(16, d_sub)` effective multiplier `a_mu * g_{mu,b} * c_{mu,b,c} * M_{mu,b,c}` in FP32."""
        with torch.amp.autocast("cuda", enabled=False):
            m = metric.lower()
            g, a = self.get_gates(m)                                 # g: (16,) structurally masked, a: ()
            ch_mask = self.get_channel_mask(m).float()               # (16, d_sub)
            w = a * g.unsqueeze(-1) * ch_mask
            if self.v3_mode and self.raw_ch_gates is not None:
                raw_c = self.raw_ch_gates[m].float()
                c_mod = F.softplus(raw_c)
                # Preserve Theorem 1(ii) strict MBR lower-bound positivity c_mbr > 0 on B0/B1 endpoints
                # with smooth non-zero gradient everywhere (equals 1.0 at init, strictly > 0.05 everywhere)
                ep_shift = _softplus_inv(1.0) - _softplus_inv(0.95)
                c_ep = 0.05 + F.softplus(raw_c - ep_shift)
                mbr_ep = torch.zeros_like(c_mod, dtype=torch.bool)
                mbr_ep[0, 0] = True
                mbr_ep[0, -1] = True
                mbr_ep[1, 0] = True
                mbr_ep[1, -1] = True
                c_mod = torch.where(mbr_ep, c_ep, c_mod)
                w = w * c_mod
            return w

    def mbr_pruning_factor_iso(self, metric: str, n_quantiles: Optional[int] = None) -> float:
        """
        Exact Theorem 1(ii) isotropic MBR lower-bound constant `c_mbr > 0`:
          c_mbr * d_MBR_iso(X, Y) <= ||Phi_{mu, B0:B1}(X) - Phi_{mu, B0:B1}(Y)||_2 <= ||Phi_mu(X) - Phi_mu(Y)||_2
        where `c_mbr = sqrt(2 * omega_0) * min(w[0, 0], w[0, -1], w[1, 0], w[1, -1])` and `omega_0 = 1 / (Q * (Q - 1))`.
        """
        Q = self.d_sub if n_quantiles is None else int(n_quantiles)
        omega_0 = 1.0 / float(Q * (Q - 1))
        with torch.no_grad():
            w = self.get_effective_channel_weights(metric)
            g_min = float(min(
                w[0, 0].item(),
                w[0, -1].item(),
                w[1, 0].item(),
                w[1, -1].item(),
            ))
        return math.sqrt(2.0 * omega_0) * g_min

    def apply(self, blocks: List[torch.Tensor], metric: Optional[str] = None) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            if metric is None or metric.lower() == "none":
                return torch.cat([b.float() for b in blocks], dim=-1)
            w = self.get_effective_channel_weights(metric)  # (16, d_sub)
            gated = [blk.float() * w[idx].unsqueeze(0) for idx, blk in enumerate(blocks)]
            return torch.cat(gated, dim=-1)


# ---------------------------------------------------------------------------
# Stage-1 Cross-Attention JEPA & Set-JEPA Predictors (`_pad_to_mult8` safe!)
# ---------------------------------------------------------------------------

class _CrossAttnBlock1DRoPE(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = float(dropout)
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wkv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=2 * d_model, dropout=dropout)

        n_pairs = self.d_head // 2
        freq_s = torch.logspace(
            math.log10(0.5 * math.pi),
            math.log10(16.0 * math.pi),
            steps=n_pairs,
            dtype=torch.float32,
        )
        self.register_buffer("freq_s", freq_s, persistent=False)

    def _rope1d(self, x: torch.Tensor, pos_s: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            ang = (pos_s.float().unsqueeze(-1) * self.freq_s.view(1, 1, -1)).unsqueeze(1)
            c = torch.cos(ang).to(dtype=x.dtype)
            s = torch.sin(ang).to(dtype=x.dtype)
        return _rotate_half_pairs(x, c, s)

    def forward(
        self,
        q_tok: torch.Tensor,      # (B, Sq_pad, D)
        kv_tok: torch.Tensor,     # (B, Sk_pad, D)
        q_pos_s: torch.Tensor,    # (B, Sq_pad)
        kv_pos_s: torch.Tensor,   # (B, Sk_pad)
        kv_valid: torch.Tensor,   # (B, 1, 1, Sk_pad) bool
    ) -> torch.Tensor:
        B, Sq, D = q_tok.shape
        Sk = kv_tok.shape[1]
        q = self.wq(self.q_norm(q_tok)).view(B, Sq, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.wkv(self.kv_norm(kv_tok)).view(B, Sk, 2, self.n_heads, self.d_head)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        q = self._rope1d(q, q_pos_s)
        k = self._rope1d(k, kv_pos_s)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=kv_valid,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(B, Sq, D)
        q_tok = q_tok + self.proj(out)
        q_tok = q_tok + self.ffn(self.ffn_norm(q_tok))
        return q_tok


class JEPACrossAttnPredictor(nn.Module):
    """
    2-Layer 1D Arc-Length RoPE Cross-Attention Predictor for `h_seq` masked spans.
    Queries receive ONLY target arc-length `s_bar_tgt` (never target 2D `(x, y)`),
    attending to visible context `h_seq_vis` at `s_bar_vis`. Both `S_q` and `S_k`
    are padded to multiples of 8 via `_pad_to_mult8`.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.d_model = int(d_model)
        self.query_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.query_token, std=0.02)
        self.s_proj = nn.Linear(1, d_model)
        self.layers = nn.ModuleList([
            _CrossAttnBlock1DRoPE(d_model=d_model, n_heads=n_heads, dropout=0.0)
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        h_seq_vis: torch.Tensor,  # (B, Sv, D)
        s_bar_vis: torch.Tensor,  # (B, Sv)
        mask_vis: torch.Tensor,   # (B, Sv) bool
        s_bar_tgt: torch.Tensor,  # (B, Sm)
    ) -> torch.Tensor:
        B, Sm = s_bar_tgt.shape
        if Sm == 0:
            return torch.zeros((B, 0, self.d_model), device=h_seq_vis.device, dtype=torch.float32)

        empty_v = ~mask_vis.any(dim=1)
        safe_v = mask_vis.clone() if bool(empty_v.any()) else mask_vis
        if bool(empty_v.any()):
            safe_v[empty_v, 0] = True

        with torch.amp.autocast("cuda", enabled=False):
            q0 = self.query_token.float() + self.s_proj(s_bar_tgt.float().unsqueeze(-1))
        q = q0.to(dtype=h_seq_vis.dtype)

        q_pad, _ = _pad_to_mult8(q, dim=1, value=0.0)
        qs_pad, _ = _pad_to_mult8(s_bar_tgt, dim=1, value=0.0)
        kv_pad, _ = _pad_to_mult8(h_seq_vis, dim=1, value=0.0)
        ks_pad, _ = _pad_to_mult8(s_bar_vis, dim=1, value=0.0)
        mv_pad, _ = _pad_to_mult8(safe_v, dim=1, value=0.0)

        kv_valid = mv_pad.view(B, 1, 1, mv_pad.shape[1])
        for layer in self.layers:
            q_pad = layer(q_pad, kv_pad, qs_pad, ks_pad, kv_valid)
        pred = self.out_proj(self.out_norm(q_pad[:, :Sm, :]))
        return pred


class SetJEPACrossAttnPredictor(nn.Module):
    """
    1-Layer 2D Hexagonal RoPE Cross-Attention Predictor for `h_set` masked points.
    Queries at `p_tilde_tgt` attend to visible `h_set_vis` at `p_tilde_vis` to
    predict contextualized set-geometry `sg(EMA h_set[M])` (e.g., curvature/density
    context from surrounding visible points). Both `S_q` and `S_k` padded to mult-8.
    """

    def __init__(
        self,
        d_set: int = 128,
        n_heads: int = 2,
        r_clip: float = R_CLIP_DEFAULT,
    ):
        super().__init__()
        self.d_set = int(d_set)
        self.n_heads = int(n_heads)
        self.d_head = d_set // n_heads
        self.query_token = nn.Parameter(torch.zeros(1, 1, d_set))
        nn.init.normal_(self.query_token, std=0.02)
        self.rope2d = HexagonalMultiScale2DRoPE(
            d_head=self.d_head, r_clip=r_clip, include_arc=False
        )
        self.q_norm = nn.LayerNorm(d_set)
        self.kv_norm = nn.LayerNorm(d_set)
        self.wq = nn.Linear(d_set, d_set, bias=False)
        self.wkv = nn.Linear(d_set, 2 * d_set, bias=False)
        self.proj = nn.Linear(d_set, d_set, bias=False)
        self.ffn_norm = nn.LayerNorm(d_set)
        self.ffn = SwiGLUFFN(d_model=d_set, d_ff=2 * d_set, dropout=0.0)
        self.out_norm = nn.LayerNorm(d_set)
        self.out_proj = nn.Linear(d_set, d_set)

    def forward(
        self,
        h_set_vis: torch.Tensor,    # (B, Sv, d_set)
        p_tilde_vis: torch.Tensor,  # (B, Sv, 2)
        mask_vis: torch.Tensor,     # (B, Sv) bool
        p_tilde_tgt: torch.Tensor,  # (B, Sm, 2)
    ) -> torch.Tensor:
        B, Sm, _ = p_tilde_tgt.shape
        if Sm == 0:
            return torch.zeros((B, 0, self.d_set), device=h_set_vis.device, dtype=torch.float32)

        empty_v = ~mask_vis.any(dim=1)
        safe_v = mask_vis.clone() if bool(empty_v.any()) else mask_vis
        if bool(empty_v.any()):
            safe_v[empty_v, 0] = True

        q0 = self.query_token.to(dtype=h_set_vis.dtype).expand(B, Sm, self.d_set)
        q_pad, _ = _pad_to_mult8(q0, dim=1, value=0.0)
        qp_pad, _ = _pad_to_mult8(p_tilde_tgt, dim=1, value=0.0)
        kv_pad, _ = _pad_to_mult8(h_set_vis, dim=1, value=0.0)
        kp_pad, _ = _pad_to_mult8(p_tilde_vis, dim=1, value=0.0)
        mv_pad, _ = _pad_to_mult8(safe_v, dim=1, value=0.0)

        Sq = q_pad.shape[1]
        Sk = kv_pad.shape[1]
        q = self.wq(self.q_norm(q_pad)).view(B, Sq, self.n_heads, self.d_head).transpose(1, 2)
        kv = self.wkv(self.kv_norm(kv_pad)).view(B, Sk, 2, self.n_heads, self.d_head)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        cos_q, sin_q = self.rope2d.build_cos_sin(qp_pad, pos_s=None, n_aux=0)
        cos_k, sin_k = self.rope2d.build_cos_sin(kp_pad, pos_s=None, n_aux=0)
        q = _rotate_half_pairs(q, cos_q.to(q.dtype), sin_q.to(q.dtype))
        k = _rotate_half_pairs(k, cos_k.to(k.dtype), sin_k.to(k.dtype))

        kv_valid = mv_pad.view(B, 1, 1, Sk)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=kv_valid, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, Sq, self.d_set)
        q_pad = q_pad + self.proj(out)
        q_pad = q_pad + self.ffn(self.ffn_norm(q_pad))
        return self.out_proj(self.out_norm(q_pad[:, :Sm, :]))


# ---------------------------------------------------------------------------
# Complete TrajMIQ Model
# ---------------------------------------------------------------------------

class TrajMIQModel(nn.Module):
    """
    Complete TrajMIQ v2.6 model:
      - `TrajMIQBackbone` (`h_seq` + `SetAttentionBranch` `h_set` + `[CLS]/[ENDPT]/[STATS]`)
      - `TrajMIQHead` (16 width-parametric blocks `B0..B15`, FP32 enforced, zero `F.normalize`)
      - `MeasureGateBank` (hard parity binary masks + positive scalar gates)
      - Stage-1 auxiliary predictors (`jepa_cross_predictor`, `set_jepa_predictor`, `scale_head`)
    """

    def __init__(
        self,
        d_model: int = 256,
        d_set: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 768,
        embed_dim: int = 128,
        dropout: float = 0.05,
        r_clip: float = R_CLIP_DEFAULT,
        l0_scale: float = 50.0,
        l_arc0_scale: float = 1.0,
        t0_scale: float = 300.0,
        v0_scale: float = 1.0,
        erp_gap_iso: Tuple[float, float] = (0.0, 0.0),
        coord_only: bool = True,
        use_stiefel_qr: bool = True,
        use_gauss_lobatto: bool = True,
        zero_dyadic_blocks: bool = False,
        zero_mass_blocks: bool = False,
        posthoc_dense_ablation: bool = False,
        disable_measure_gates: bool = False,
        sphere_l2_ablation: bool = False,
        v3_mode: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_set = int(d_set)
        self.embed_dim = int(embed_dim)
        self.coord_only = bool(coord_only)
        self.disable_measure_gates = bool(disable_measure_gates)
        self.sphere_l2_ablation = bool(sphere_l2_ablation)
        self.v3_mode = bool(v3_mode)

        self.backbone = TrajMIQBackbone(
            d_model=d_model,
            d_set=d_set,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            r_clip=r_clip,
            l0_scale=l0_scale,
            l_arc0_scale=l_arc0_scale,
            t0_scale=t0_scale,
            v0_scale=v0_scale,
            erp_gap_iso=erp_gap_iso,
            coord_only=coord_only,
            v3_mode=v3_mode,
        )
        self.head = TrajMIQHead(
            d_model=d_model,
            d_set=d_set,
            embed_dim=embed_dim,
            r_clip=r_clip,
            l0_scale=l0_scale,
            l_arc0_scale=l_arc0_scale,
            coord_only=coord_only,
            use_stiefel_qr=use_stiefel_qr,
            use_gauss_lobatto=use_gauss_lobatto,
            zero_dyadic_blocks=zero_dyadic_blocks,
            zero_mass_blocks=zero_mass_blocks,
            posthoc_dense_ablation=posthoc_dense_ablation,
            v3_mode=v3_mode,
        )
        self.gates = MeasureGateBank(
            n_blocks=NUM_HEAD_BLOCKS,
            d_sub=embed_dim // NUM_HEAD_BLOCKS,
            coord_only=coord_only,
            v3_mode=v3_mode,
        )

        # Stage-1 Auxiliary Heads (unused at retrieval time):
        self.jepa_cross_predictor = JEPACrossAttnPredictor(
            d_model=d_model, n_heads=n_heads, n_layers=2
        )
        self.set_jepa_predictor = SetJEPACrossAttnPredictor(
            d_set=d_set, n_heads=2, r_clip=r_clip
        )
        # Keep lightweight MLP alias for any external synthetic diagnostic
        self.jepa_predictor = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # 2D Scale Supervision Head on visible h_cls -> [log1p(L_raw), log1p(L_arc)]
        self.scale_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def set_dropout(self, p: float) -> None:
        """Deterministically set dropout across all Dropout & Transformer layers (e.g., p=0.0 in Stage-2)."""
        p = float(p)
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = p
            elif hasattr(m, "dropout") and isinstance(getattr(m, "dropout"), float):
                m.dropout = p

    def forward(
        self,
        p_tilde: torch.Tensor,
        ch3: torch.Tensor,
        kin: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        metric: Optional[str] = None,
        use_bf16_backbone: bool = True,
        p_iso: Optional[torch.Tensor] = None,
        m_trap: Optional[torch.Tensor] = None,
        raw_mbr_iso: Optional[torch.Tensor] = None,
        raw_b14: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Dict[str, torch.Tensor]]:
        p_iso_use = p_tilde if p_iso is None else p_iso
        use_amp = use_bf16_backbone and p_tilde.is_cuda and device_supports_native_bf16(p_tilde.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            bb_out = self.backbone(
                p_tilde,
                ch3,
                kin,
                scalars,
                mask,
                je_mask=None,
                p_iso=p_iso_use,
                bidirectional_parity=self.v3_mode,
            )
        # Head and MeasureGateBank ALWAYS execute in FP32 outside autocast
        _, blocks = self.head(
            bb_out, ch3, scalars, mask,
            p_iso=p_iso_use, m_trap=m_trap, raw_mbr_iso=raw_mbr_iso, raw_b14=raw_b14,
        )
        eff_metric = None if self.disable_measure_gates else metric
        emb = self.gates.apply(blocks, metric=eff_metric)
        if self.head.posthoc_dense is not None:
            with torch.amp.autocast("cuda", enabled=False):
                emb = self.head.posthoc_dense(emb.float())
                blocks = list(emb.split(self.head.d_sub, dim=-1))
        if self.sphere_l2_ablation:
            with torch.amp.autocast("cuda", enabled=False):
                ef = emb.float()
                emb = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                blocks = list(emb.split(self.head.d_sub, dim=-1))
        return emb, blocks, bb_out

    @torch.no_grad()
    def load_pretrained_stage1(
        self,
        state_dict: Dict[str, torch.Tensor],
        ckpt_v3_mode: bool = False,
    ) -> Tuple[List[str], List[str]]:
        """
        Safely load a Stage-1 checkpoint into either `v2.6` or `v3_mode=True`,
        preserving `STRUCTURAL_BLOCK_MASKS_V3` and adapting any changed Stiefel
        projection slices followed by exact QR retraction.
        """
        if bool(ckpt_v3_mode) == self.v3_mode:
            res = self.load_state_dict(state_dict, strict=False)
            self.retract_all_stiefel()
            return list(res.missing_keys), list(res.unexpected_keys)

        cur_sd = self.state_dict()
        adapted: Dict[str, torch.Tensor] = {}
        for k, src in state_dict.items():
            if k.startswith("gates.mask_"):
                # Preserve target model's structural block masks (v2.6 vs v3 differ structurally)
                continue
            if k.startswith("gates.raw_ch_gates") or k.startswith("head.raw_psi_scale") or k == "head.raw_beta_b14":
                # Per-channel gates, subspace singular scales, and B14 calibration are version-specific;
                # keep fresh target initialization on cross-version load
                continue
            if k not in cur_sd:
                continue
            dst = cur_sd[k]
            if src.shape == dst.shape:
                adapted[k] = src
            elif src.ndim == 2 and dst.ndim == 2 and k.startswith("head."):
                r = min(src.shape[0], dst.shape[0])
                c = min(src.shape[1], dst.shape[1])
                patched = dst.clone()
                # Zero new input rows on existing columns 0..c-1 so pretrained orthonormal
                # Stiefel subspace columns remain undistorted prior to polar retraction (BUG-05)!
                patched[:, :c] = 0.0
                patched[:r, :c] = src[:r, :c].to(dtype=dst.dtype, device=dst.device)
                adapted[k] = patched
        res = self.load_state_dict(adapted, strict=False)
        self.retract_all_stiefel()
        return list(res.missing_keys), list(res.unexpected_keys)

    @torch.no_grad()
    def retract_all_stiefel(self) -> None:
        self.head.retract_all_stiefel()

    @torch.no_grad()
    def max_stiefel_ortho_error(self) -> float:
        return self.head.max_stiefel_ortho_error()

    @torch.no_grad()
    def get_embedding(
        self,
        batch_or_p_tilde: Any,
        ch3: Optional[torch.Tensor] = None,
        kin: Optional[torch.Tensor] = None,
        scalars: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        metric: Optional[str] = None,
        use_bf16_backbone: bool = True,
        p_iso: Optional[torch.Tensor] = None,
        m_trap: Optional[torch.Tensor] = None,
        raw_mbr_iso: Optional[torch.Tensor] = None,
        raw_b14: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Inference embedding extraction. Accepts either a `batch` dict or explicit
        tensors. Returns UNNORMALIZED R^D Euclidean vector identical to Stage-2 forward().
        """
        if isinstance(batch_or_p_tilde, dict):
            b = batch_or_p_tilde
            p_t = b["p_tilde"]
            c_t = b["ch3"]
            k_t = b["kin"]
            s_t = b["scalars"]
            m_t = b["mask"]
            p_iso_t = b.get("p_iso", p_iso)
            m_trap_t = b.get("m_trap", m_trap)
            mbr_t = b.get("raw_mbr_iso", raw_mbr_iso)
            b14_t = b.get("raw_b14", raw_b14)
        else:
            assert ch3 is not None and kin is not None and scalars is not None and mask is not None
            p_t, c_t, k_t, s_t, m_t = batch_or_p_tilde, ch3, kin, scalars, mask
            p_iso_t, m_trap_t, mbr_t, b14_t = p_iso, m_trap, raw_mbr_iso, raw_b14

        emb, _, _ = self.forward(
            p_t,
            c_t,
            k_t,
            s_t,
            m_t,
            metric=metric,
            use_bf16_backbone=use_bf16_backbone,
            p_iso=p_iso_t,
            m_trap=m_trap_t,
            raw_mbr_iso=mbr_t,
            raw_b14=b14_t,
        )
        return emb
