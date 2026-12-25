#!/usr/bin/env python3
"""
Round-3 Experiment E2 (N1):
1. Exact L_raw > 256 census across Porto-10K, T-Drive-10K, GeoLife-10K (all / train / test).
2. Side-feature parity control: TrajGAT + RawScalars (fusing the exact same pre-compaction
   raw scalars [log1p(L_raw/L_0), log1p(l_arc/l_0), asinh(Phi_rad/L_0), mean_x, mean_y]
   used by TrajMIQ B_14 into TrajGAT's 128-D head), evaluated under FP32, PQ16, and OPQ16
   on GeoLife ERP/DTW and Porto ERP/DTW (plus L_raw <= 256 subset HR@10).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn


from trajmiq import baselines as rb
from trajmiq.experiments.baseline_opq import _eval_pq_opq_and_subset
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache


class TrajGATWithRawScalars(nn.Module):
    """Exact TrajGATBaseline augmented with TrajMIQ's 5 pre-compaction B14 raw scalars."""

    def __init__(self, n_qtree_cells: int, embed_dim: int = 128, d_model: int = 128):
        super().__init__()
        self.base = rb.TrajGATBaseline(n_qtree_cells=n_qtree_cells, embed_dim=d_model, d_model=d_model)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.fuse_out = nn.Linear(d_model + 64, embed_dim)

    def forward(self, batch: Dict[str, torch.Tensor], aux: Dict[str, torch.Tensor]) -> torch.Tensor:
        h_base = self.base(batch, aux)
        raw_b14 = batch["raw_b14"].float()  # (B, 6): [L_raw/L0, l_arc/l0, rad/L0, erp/L0, mx, my]
        s_feat = torch.stack([
            torch.log1p(raw_b14[:, 0].clamp(min=0.0)),
            torch.log1p(raw_b14[:, 1].clamp(min=0.0)),
            torch.asinh(raw_b14[:, 2].clamp(min=-1e4, max=1e6)),
            2.0 * torch.asinh(0.5 * raw_b14[:, 4]),
            2.0 * torch.asinh(0.5 * raw_b14[:, 5]),
        ], dim=-1)
        h_sc = self.scalar_mlp(s_feat)
        return self.fuse_out(torch.cat([h_base, h_sc], dim=-1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="results/r3_n1_parity")
    ap.add_argument("--seed", type=int, default=2021)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_end, val_end = 6000, 7000
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Exact L_raw > 256 census across all 3 10K corpora
    census: Dict[str, Any] = {}
    caches: Dict[str, Any] = {}
    for ds in ["porto", "tdrive", "geolife"]:
        corpus, normalizer, store, ct128 = prepare_or_load_dataset_cache(
            dataset=ds, data_root=Path(args.data_dir), train_end=train_end, max_len=256, coord_only=True
        )
        lens = np.diff(corpus.offsets).astype(np.int64)
        census[ds] = {
            "n_total": int(len(lens)),
            "len_min": int(lens.min()),
            "len_median": float(np.median(lens)),
            "len_mean": float(np.mean(lens)),
            "len_max": int(lens.max()),
            "n_all_gt256": int(np.sum(lens > 256)),
            "frac_all_gt256": float(np.mean(lens > 256)),
            "n_test_gt256": int(np.sum(lens[val_end:] > 256)),
            "frac_test_gt256": float(np.mean(lens[val_end:] > 256)),
            "test_le256_mask_indices": np.where(lens[val_end:] <= 256)[0].tolist(),
        }
        print(
            f"[CENSUS {ds}] max={lens.max()} mean={lens.mean():.1f} "
            f"all>256: {census[ds]['n_all_gt256']}/{len(lens)} ({census[ds]['frac_all_gt256']*100:.2f}%) | "
            f"test>256: {census[ds]['n_test_gt256']}/3000 ({census[ds]['frac_test_gt256']*100:.2f}%)",
            flush=True,
        )
        caches[ds] = (corpus, normalizer, store, lens)

    with open(out_root / "length_census.json", "w", encoding="utf-8") as f:
        json.dump(census, f, indent=2)

    # 2. Side-feature parity control: TrajGAT + RawScalars on GeoLife ERP/DTW and Porto ERP/DTW
    parity_runs = [
        ("geolife", "erp"),
        ("geolife", "dtw"),
        ("porto", "erp"),
        ("porto", "dtw"),
    ]
    parity_results: Dict[str, Any] = {}
    for ds, metric in parity_runs:
        corpus, normalizer, store, lens = caches[ds]
        aux_np = rb.build_spatial_aux_features(store)
        dist_mat = load_gt_distance_matrix(ds, metric, Path(args.data_dir))

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        t0 = time.perf_counter()
        model = TrajGATWithRawScalars(n_qtree_cells=int(aux_np["n_qtree_cells"]), embed_dim=128).to(device)
        z_all, sigma_mu, train_info = rb.train_supervised_baseline(
            model=model,
            method="trajgat",
            store=store,
            aux_np=aux_np,
            dist_matrix=dist_mat,
            train_end=train_end,
            val_end=val_end,
            device=device,
            epochs=25,
            seed=args.seed,
        )
        res = _eval_pq_opq_and_subset(z_all, dist_mat, lens, train_end, val_end)
        key = f"trajgat_rawscalars_{ds}_{metric}_s{args.seed}"
        parity_results[key] = {
            "dataset": ds,
            "metric": metric,
            "wall_sec": float(time.perf_counter() - t0),
            "train_info": train_info,
            **res,
        }
        print(
            f"[PARITY {key}] ({parity_results[key]['wall_sec']:.1f}s) "
            f"FP32={res['FP32']['FP32_HR@10']*100:.2f}% "
            f"PQ16={res['PQ16']['PQ16_HR@10']*100:.2f}% "
            f"OPQ16={res['OPQ16']['OPQ16_HR@10']*100:.2f}% "
            f"| L<=256 FP32={res['FP32_le256']['FP32_short_HR@10']*100:.2f}%",
            flush=True,
        )

    with open(out_root / "trajgat_rawscalars_results.json", "w", encoding="utf-8") as f:
        json.dump(parity_results, f, indent=2)
    print("[EXP E2 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
