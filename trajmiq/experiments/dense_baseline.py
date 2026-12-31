"""Dense stage-2 readout on a TrajMIQ-pretrained dual backbone, not dense pretraining.

Install after strict stage-1 loading and before creating the optimizer or EMA.
Both arms start with the same MLP. The caller supplies the gate bank; block
boundaries here are only for shared indexing, not claims of geometric parity.
"""
from __future__ import annotations

import torch
from torch import nn


class DenseSharedHead(nn.Module):
    embed_dim = 128
    n_blocks = 16
    d_sub = 8
    # TrajMIQModel and the shared trainer consult these even for a plain readout.
    posthoc_dense = None
    use_stiefel_qr = False
    use_gauss_lobatto = False
    zero_dyadic_blocks = True
    zero_mass_blocks = True

    def __init__(self, d_model, d_set, l0_scale, l_arc0_scale, budget, masked):
        super().__init__()
        self.d_model = d_model
        self.d_set = d_set
        self.l0_scale = l0_scale
        self.l_arc0_scale = l_arc0_scale
        self.masked = masked  # Intended gate policy only; never mask the shared psi.

        # Both directions of three global tokens and one mean, set mean,
        # and the 19 coordinate-only statistics, each included once.
        self.in_dim = 8 * d_model + d_set + 19
        width = 2 * self.embed_dim
        # Each hidden unit adds a bias and two LayerNorm parameters. No final
        # bias: a common translation cancels from every retrieval distance.
        hidden = round((budget - width * (self.embed_dim + 3)) / (self.in_dim + width + 3))
        if hidden < 1:
            raise ValueError('Expected the parameter budget of the full TrajMIQ head')
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, self.embed_dim, bias=False),
        )

    def stiefel_modules(self):
        return []

    def retract_all_stiefel(self) -> None:
        pass

    def max_stiefel_ortho_error(self) -> float:
        return 0.0

    def _raw_stats(self, scalars, raw_mbr_iso, raw_b14):
        sc = scalars.float()
        batch = sc.shape[0]
        assert sc.shape == (batch, 24)
        # Never recompute extrema from the compacted trajectory. TrajMIQModel
        # also accepts just scalars, which carry the same pre-compaction data.
        mbr = sc[:, :4] if raw_mbr_iso is None else raw_mbr_iso.float()
        assert mbr.shape == (batch, 4)
        if raw_b14 is None:
            count = torch.expm1(sc[:, 4:5].clamp_min(0)) / self.l0_scale
            arc = torch.expm1(sc[:, 5:6].clamp_min(0)) / self.l_arc0_scale
            stats = torch.cat((count, arc, sc[:, 6:9]), dim=-1)
        else:
            assert raw_b14.shape == (batch, 6)
            # Field 3 (ERP gap) is excluded in coordinate-only mode.
            stats = torch.cat((raw_b14[:, :3], raw_b14[:, 4:6]), dim=-1).float()
        # Compress heavy tails pointwise; the endpoints, chord and tortuosity
        # are already transformed in preprocessing.
        raw = torch.cat((mbr, stats, sc[:, 9:13]), dim=-1)
        return torch.cat((torch.asinh(raw), sc[:, 13:19]), dim=-1)

    def forward(self, backbone_out, ch3, scalars, mask, p_iso=None, m_trap=None,
                raw_mbr_iso=None, raw_b14=None):
        with torch.amp.autocast(mask.device.type, enabled=False):
            assert mask.ndim == 2 and mask.dtype == torch.bool
            batch, length = mask.shape
            denom = mask.sum(dim=1, keepdim=True).float().clamp_min(1)
            padding = ~mask.unsqueeze(-1)

            def mean(key, dim):
                tokens = backbone_out[key]
                assert tokens.shape == (batch, length, dim), key
                return tokens.float().masked_fill(padding, 0).sum(dim=1) / denom

            # Consume both passes already computed by the v3 backbone. Mix
            # their outputs freely, with no parity-specific readout or routing.
            features = [mean('h_set', self.d_set)]
            for side in ('even', 'odd'):
                features.append(mean(f'h_seq_{side}', self.d_model))
                for token in ('cls', 'endpt', 'stats'):
                    key = f'h_{token}_{side}'
                    value = backbone_out[key]
                    assert value.shape == (batch, self.d_model), key
                    features.append(value.float())
            features.append(self._raw_stats(scalars, raw_mbr_iso, raw_b14))
            pooled = torch.cat(features, dim=-1)
            assert pooled.shape == (batch, self.in_dim)
            psi = self.mlp(pooled)
            assert psi.shape == (batch, self.embed_dim) and psi.dtype == torch.float32
            return psi, list(psi.split(self.d_sub, dim=-1))


def install_dense_head(model, masked: bool, seed: int):
    """Replace only the loaded readout. For masked=False install UnmaskedGates next."""
    if not (model.v3_mode and model.coord_only and len(model.backbone.layers) == 6
            and model.embed_dim == 128 and not model.disable_measure_gates
            and not model.sphere_l2_ablation and model.head.posthoc_dense is None):
        raise ValueError('Expected the six-layer coordinate-only shared TrajMIQ model')
    budget = sum(p.numel() for p in model.head.parameters())
    # Isolate initialization from the training RNG, including accelerator RNGs.
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        head = DenseSharedHead(model.d_model, model.d_set, model.head.l0_scale,
                               model.head.l_arc0_scale, budget, masked)
    device = next(model.backbone.parameters()).device
    model.head = head.to(device=device, dtype=torch.float32).train(model.training)
    return model
