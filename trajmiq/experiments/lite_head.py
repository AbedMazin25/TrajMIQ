"""Strictly parity- and mass-routed TrajMIQ-Lite head (229,890 params, -0.0048% vs
Full TrajMIQHead 229,901 params) + matched Fresh-Init Full head installer.

Removes 100% of geometric head machinery (ZERO Stiefel frames, ZERO LGL quantiles,
ZERO dyadic Haar/Levy, ZERO HalfCurveSymmetricQuantilePair, ZERO O(8) gauge frames)
while preserving exact Z2 orientation-reversal parity (||Phi_haus(T) - Phi_haus(T^rev)||_2 == 0)
and exact channel-2 radial mass isolation for DTW's 127-dim structural mask.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from trajmiq.core.head import MeasureGateBank, TrajMIQHead, _damped_rmsnorm, _softplus_inv


def _sym_masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Palindrome-symmetrized masked mean: 0.5*(sum(x)+sum(x_rev))/L_b (bit-exact Z2 parity)."""
    m = mask.unsqueeze(-1).float()
    xm = x * m
    cnt = m.sum(dim=1).clamp(min=1.0)
    return 0.5 * (xm.sum(dim=1) + torch.flip(xm, dims=[1]).sum(dim=1)) / cnt


def _masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    has_any = mask.any(dim=1, keepdim=True)
    masked = x.masked_fill(~mask.unsqueeze(-1), -1e30)
    out = masked.amax(dim=1)
    return torch.where(has_any, out, torch.zeros_like(out))


def _masked_odd_ext(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact Z2-odd extremum pooling: 0.5*(amax(x) + amin(x)) over valid tokens."""
    has_any = mask.any(dim=1, keepdim=True)
    hi = x.masked_fill(~mask.unsqueeze(-1), -1e30).amax(dim=1)
    lo = x.masked_fill(~mask.unsqueeze(-1), +1e30).amin(dim=1)
    out = 0.5 * (hi + lo)
    return torch.where(has_any, out, torch.zeros_like(out))


class TrajMIQLiteHead(nn.Module):
    """Parameter-matched (229,890 params) strictly Z2- and mass-routed MLP head."""

    def __init__(self, d_model: int = 256, d_set: int = 128, embed_dim: int = 128):
        super().__init__()
        assert d_model == 256 and d_set == 128 and embed_dim == 128
        self.d_model = d_model
        self.d_set = d_set
        self.embed_dim = embed_dim
        self.n_blocks = 16
        self.d_sub = 8
        self.posthoc_dense = None
        self.use_stiefel_qr = False
        self.use_gauss_lobatto = False
        self.zero_dyadic_blocks = True
        self.zero_mass_blocks = False

        # 1) Even branch: 1550 -> 80 -> 160 -> 80 (150,320 params)
        self.even_fc1 = nn.Linear(1550, 80, bias=True)
        self.even_ln1 = nn.LayerNorm(80)
        self.even_fc2 = nn.Linear(80, 160, bias=True)
        self.even_ln2 = nn.LayerNorm(160)
        self.even_out = nn.Linear(160, 80, bias=False)

        # 2) Odd branch: 1282 -> 48 -> 80 -> 40, STRICTLY bias-free (74,976 params)
        self.odd_fc1 = nn.Linear(1282, 48, bias=False)
        self.odd_fc2 = nn.Linear(48, 80, bias=False)
        self.odd_even_gate = nn.Linear(80, 80, bias=False)
        nn.init.zeros_(self.odd_even_gate.weight)
        self.odd_out = nn.Linear(80, 40, bias=False)

        # 3) Mass branch: 84 -> 48 -> 7 + isolated ch-2 radial mass (4,594 params)
        self.mass_fc1 = nn.Linear(84, 48, bias=True)
        self.mass_ln1 = nn.LayerNorm(48)
        self.mass_out = nn.Linear(48, 7, bias=False)
        self.rad_mod = nn.Linear(80, 1, bias=True)
        nn.init.zeros_(self.rad_mod.weight)
        nn.init.zeros_(self.rad_mod.bias)
        self.raw_rad_scale = nn.Parameter(torch.tensor(_softplus_inv(0.10), dtype=torch.float32))

    def stiefel_modules(self) -> List[nn.Module]:
        return []

    @torch.no_grad()
    def retract_all_stiefel(self) -> None:
        return None

    @torch.no_grad()
    def max_stiefel_ortho_error(self) -> float:
        return 0.0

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
        with torch.amp.autocast(mask.device.type, enabled=False):
            eff_mask = backbone_out.get("vis_mask", mask)
            has_any = eff_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(has_any, eff_mask, mask)

            h_set = backbone_out["h_set"].float()
            h_seq_even = backbone_out.get("h_seq_even", backbone_out["h_seq"]).float()
            h_seq_odd = backbone_out.get("h_seq_odd", torch.zeros_like(h_seq_even)).float()
            h_cls_even = backbone_out.get("h_cls_even", backbone_out["h_cls"]).float()
            h_cls_odd = backbone_out.get("h_cls_odd", torch.zeros_like(h_cls_even)).float()
            h_endpt_even = backbone_out.get("h_endpt_even", backbone_out["h_endpt"]).float()
            h_endpt_odd = backbone_out.get("h_endpt_odd", torch.zeros_like(h_endpt_even)).float()
            h_stats_even = backbone_out.get("h_stats_even", backbone_out["h_stats"]).float()
            h_stats_odd = backbone_out.get("h_stats_odd", torch.zeros_like(h_stats_even)).float()

            sc = scalars.float()
            mbr = raw_mbr_iso.float() if raw_mbr_iso is not None else sc[:, 0:4]
            # 14D strictly +1 EVEN intensive raw scalars (excludes extensive L_raw, L_arc, radial_sum!)
            ep_sum = 0.5 * (sc[:, 13:15] + sc[:, 15:17])
            ep_diff = 0.5 * (sc[:, 15:17] - sc[:, 13:15])
            raw_even = torch.cat([
                torch.asinh(mbr),
                torch.asinh(sc[:, 7:9]),    # mean_xy
                torch.asinh(sc[:, 9:11]),   # std_xy
                torch.asinh(sc[:, 11:13]),  # span_xy
                ep_sum,
                sc[:, 17:19],               # chord_len, tortuosity
            ], dim=-1)  # (B, 14)

            x_even = torch.cat([
                _sym_masked_mean(h_set, eff_mask),
                _masked_max(h_set, eff_mask),
                _sym_masked_mean(h_seq_even, eff_mask),
                _masked_max(h_seq_even, eff_mask),
                h_cls_even, h_endpt_even, h_stats_even,
                raw_even,
            ], dim=-1)  # (B, 1550)

            x_odd = torch.cat([
                _sym_masked_mean(h_seq_odd, eff_mask),
                _masked_odd_ext(h_seq_odd, eff_mask),
                h_cls_odd, h_endpt_odd, h_stats_odd,
                ep_diff,
            ], dim=-1)  # (B, 1282)

            # Even forward
            e_h1 = F.gelu(self.even_ln1(self.even_fc1(x_even)))
            e_h2 = F.gelu(self.even_ln2(self.even_fc2(e_h1)))
            even_80 = self.even_out(e_h2)
            e_blocks = list(even_80.split(8, dim=-1))  # 10 blocks: e_0..e_9

            # Odd forward (strictly bias-free + damped RMSNorm + even-context gate)
            x_odd_n = _damped_rmsnorm(x_odd, tau=0.05)
            o_h1 = torch.tanh(self.odd_fc1(x_odd_n))
            o_h2 = torch.tanh(self.odd_fc2(o_h1))
            o_gate = 1.0 + torch.tanh(self.odd_even_gate(e_h1))
            odd_40 = self.odd_out(o_h2 * o_gate)
            o_blocks = list(odd_40.split(8, dim=-1))  # 5 blocks: o_0..o_4

            # Mass forward (channel 2 strictly isolated to radial_sum/L_0!)
            if raw_b14 is not None:
                rb = raw_b14.float()
                l_ratio = rb[:, 0:1].clamp(min=0.0)
                a_ratio = rb[:, 1:2].clamp(min=0.0)
                rad_raw = rb[:, 2:3].clamp(-1e4, 1e6)
                mean_xy = rb[:, 4:6]
            else:
                l_ratio = torch.expm1(sc[:, 4:5].clamp(min=0.0))
                a_ratio = torch.expm1(sc[:, 5:6].clamp(min=0.0))
                rad_raw = sc[:, 6:7].clamp(-1e4, 1e6)
                mean_xy = sc[:, 7:9]
            b14_nonrad = torch.cat([
                torch.log1p(l_ratio),
                torch.log1p(a_ratio),
                torch.asinh(mean_xy),
            ], dim=-1)  # (B, 4)
            m_h = F.gelu(self.mass_ln1(self.mass_fc1(torch.cat([e_h1, b14_nonrad], dim=-1))))
            b14_7 = self.mass_out(m_h)
            rad_feat = torch.asinh(rad_raw)
            b14_ch2 = F.softplus(self.raw_rad_scale) * (1.0 + 0.5 * torch.tanh(self.rad_mod(e_h1))) * rad_feat
            b14 = torch.cat([b14_7[:, :2], b14_ch2, b14_7[:, 2:]], dim=-1)  # (B, 8)

            # Assemble in exact STRUCTURAL_BLOCK_MASKS_V3 order:
            # EVEN_V3=(0..8,10), ODD_V3=(9,11,12,13,15), EXT=(14)
            blocks = [
                e_blocks[0], e_blocks[1], e_blocks[2], e_blocks[3], e_blocks[4],
                e_blocks[5], e_blocks[6], e_blocks[7], e_blocks[8], o_blocks[0],
                e_blocks[9], o_blocks[1], o_blocks[2], o_blocks[3], b14, o_blocks[4],
            ]
            psi = torch.cat(blocks, dim=-1)
            return psi, blocks


def install_lite_head(model: nn.Module, seed: int) -> nn.Module:
    device = next(model.parameters()).device
    training = model.training
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        head = TrajMIQLiteHead(d_model=model.d_model, d_set=model.d_set, embed_dim=model.embed_dim)
        gates = MeasureGateBank(n_blocks=16, d_sub=8, coord_only=True, v3_mode=True)
    model.head = head.to(device=device, dtype=torch.float32)
    model.gates = gates.to(device=device, dtype=torch.float32)
    model.train(training)
    return model


def install_fresh_full_head(model: nn.Module, norm, seed: int) -> nn.Module:
    device = next(model.parameters()).device
    training = model.training
    s1_u_b8 = model.head.b8_even_frame.u_raw.detach().cpu().clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        head = TrajMIQHead(
            d_model=model.d_model, d_set=model.d_set, embed_dim=model.embed_dim,
            r_clip=norm.r_clip, l0_scale=norm.l0_scale, l_arc0_scale=norm.l_arc0_scale,
            coord_only=True, use_stiefel_qr=True, use_gauss_lobatto=True,
            zero_dyadic_blocks=False, zero_mass_blocks=False,
            posthoc_dense_ablation=False, v3_mode=True,
        )
        gates = MeasureGateBank(n_blocks=16, d_sub=8, coord_only=True, v3_mode=True)
    model.head = head.to(device=device, dtype=torch.float32)
    model.gates = gates.to(device=device, dtype=torch.float32)
    model.retract_all_stiefel()
    if torch.allclose(model.head.b8_even_frame.u_raw.detach().cpu(), s1_u_b8):
        raise RuntimeError("Fresh full head failed to replace Stage-1 head weights!")
    model.train(training)
    return model
