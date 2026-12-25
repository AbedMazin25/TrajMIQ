#!/usr/bin/env python3
"""
V6 Experiment 1 (Priority #1):
Controlled head-to-head comparison at IDENTICAL 4 B/metric (one shared 16-byte PQ16 code)
on Porto-10K (6-layer v3_mode=True, initialized from exact same Stage-1 checkpoint
`trajmiq_v3_porto_s2021_s1/stage1_best.pt`, identical 25-epoch Stage-2 shared training schedule):
  - Arm `shared_dense`: Linear(128,128) mixes all original features before gating.
    Clearing the channel masks leaves the independent hard block masks in get_gates;
    active counts are 80/128/120/128. Nested Stiefel frames remain constrained.
  - Arm `trajmiq_shared`: Unmodified TrajMIQ-Shared (16 Z2-graded 8-D Stiefel blocks + structural
    parity/extensivity masks + per-measure diagonal gates + shared 16-byte PQ16 Weighted-ADC).

Also reports: FP32 HR@10, Dedicated 64B PQ16 HR@10, Shared 4 B/m Weighted-ADC HR@10,
off-block covariance rho_off, shared PQ16 reconstruction MSE, and Hausdorff reversal invariance
error ||Phi_Haus(T) - Phi_Haus(T^rev)||_2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_DIR = Path.cwd()

from trajmiq.core.eval import (
    compute_geometry_diagnostics,
    encode_trips,
    evaluate_pq16_retrieval,
    evaluate_protocol,
    evaluate_shared_weighted_adc_pq16,
)
from trajmiq.core.head import METRIC_NAMES, TrajMIQModel
from trajmiq.core.stage2 import train_stage2_shared
from trajmiq.training import (
    load_gt_distance_matrix,
    prepare_or_load_dataset_cache,
)


class SharedDenseHeadWrapper(nn.Module):
    """Wraps TrajMIQ head output with an unconstrained dense Linear(128, 128) mixing layer."""

    def __init__(self, orig_head: nn.Module, embed_dim: int = 128, seed: int = 2021):
        super().__init__()
        self.orig_head = orig_head
        self.embed_dim = int(embed_dim)
        self.d_sub = int(getattr(orig_head, "d_sub", 8))
        self.posthoc_dense = None
        g = torch.Generator()
        g.manual_seed(seed + 777)
        self.dense_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        nn.init.xavier_uniform_(self.dense_proj.weight, generator=g)
        nn.init.zeros_(self.dense_proj.bias)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.orig_head, name)

    def forward(self, *args, **kwargs):
        psi, _ = self.orig_head(*args, **kwargs)
        with torch.amp.autocast("cuda", enabled=False):
            psi_dense = self.dense_proj(psi.float())
            blocks = list(psi_dense.split(self.d_sub, dim=-1))
        return psi_dense, blocks


@torch.no_grad()
def compute_hausdorff_reversal_error(
    model: TrajMIQModel,
    corpus,
    normalizer,
    device: torch.device,
    n_samples: int = 256,
    max_len: int = 256,
) -> Dict[str, float]:
    from trajmiq.core.preprocess import CompactedTrajectoryStore

    ids = list(range(7000, min(7000 + n_samples, corpus.n_trajs)))
    fwd = [corpus.get_traj(i) for i in ids]
    rev = [t[::-1].copy() for t in fwd]
    s_fwd = CompactedTrajectoryStore.build_from_trajs(fwd, normalizer, max_len=max_len, coord_only=model.coord_only)
    s_rev = CompactedTrajectoryStore.build_from_trajs(rev, normalizer, max_len=max_len, coord_only=model.coord_only)
    z_fwd, _ = encode_trips(model, s_fwd, device=device, metric="hausdorff", batch_size=128)
    z_rev, _ = encode_trips(model, s_rev, device=device, metric="hausdorff", batch_size=128)
    diff = np.linalg.norm(z_fwd - z_rev, axis=1)
    norm_f = np.linalg.norm(z_fwd, axis=1).clip(min=1e-8)
    return {
        "mean_l2_err": float(np.mean(diff)),
        "max_l2_err": float(np.max(diff)),
        "mean_rel_err": float(np.mean(diff / norm_f)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["shared_dense", "trajmiq_shared"], required=True)
    ap.add_argument("--dataset", default="porto")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--u-grad-cap", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument(
        "--stage1-ckpt",
        default="model/checkpoints/trajmiq_v3_porto_s2021_s1/stage1_best.pt",
    )
    ap.add_argument("--out-dir", default="results/v6_shared_dense_ablation")
    args = ap.parse_args()

    os.chdir(PROJECT_DIR)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s1_path = Path(args.stage1_ckpt)
    s1_ck = torch.load(s1_path, map_location="cpu", weights_only=False)
    print(f"[V6-SharedDense arm={args.arm}] Loaded S1 ckpt {s1_path} (ep={s1_ck.get('epoch')})", flush=True)

    train_end, val_end = 6000, 7000
    data_root = Path("data")
    corpus, normalizer, store, _ = prepare_or_load_dataset_cache(
        dataset=args.dataset, data_root=data_root, train_end=train_end, max_len=256, coord_only=True
    )

    model = TrajMIQModel(
        embed_dim=int(s1_ck.get("embed_dim", 128)),
        d_model=int(s1_ck.get("d_model", 256)),
        d_set=int(s1_ck.get("d_set", 128)),
        n_layers=int(s1_ck.get("n_layers", 6)),
        n_heads=int(s1_ck.get("n_heads", 4)),
        d_ff=int(s1_ck.get("d_ff", 768)),
        coord_only=bool(s1_ck.get("coord_only", True)),
        v3_mode=bool(s1_ck.get("v3_mode", True)),
        use_stiefel_qr=bool(s1_ck.get("use_stiefel_qr", True)),
        use_gauss_lobatto=bool(s1_ck.get("use_gauss_lobatto", True)),
    )
    sd = s1_ck.get("model_state_dict") or s1_ck.get("state_dict")
    model.load_pretrained_stage1(sd, ckpt_v3_mode=bool(s1_ck.get("v3_mode", True)))

    if args.arm == "shared_dense":
        # Reproduce the historical arm, including the remaining hard block masks.
        model.head = SharedDenseHeadWrapper(model.head, embed_dim=128, seed=args.seed)
        for m in METRIC_NAMES:
            buf_name = f"mask_{m}"
            if hasattr(model.gates, buf_name):
                getattr(model.gates, buf_name).fill_(1.0)
        # The historical top-level flag had no effect on the nested projection frames.
        print("[V6-SharedDense] Dense mixing; output block masks retained, channel masks cleared", flush=True)

    model = model.to(device)
    out_root = Path(args.out_dir) / f"{args.dataset}_{args.arm}_ep{args.epochs}_s{args.seed}"
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_root / "ckpt"

    t0 = time.time()
    best_path = train_stage2_shared(
        model=model,
        corpus=corpus,
        store=store,
        train_range=(0, train_end),
        val_range=(train_end, val_end),
        out_dir=ckpt_dir,
        device=device,
        stage1_ckpt_hash=f"v6_{args.arm}",
        epochs=args.epochs,
        anchors_per_metric=8,
        u_grad_cap=args.u_grad_cap,
        k_candidates=48,
        refresh_every=5,
        seed=args.seed,
    )
    train_sec = time.time() - t0

    # Reload best checkpoint
    best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"], strict=True)
    model = model.to(device).eval()

    # Encode shared unweighted base Psi(T) ONCE
    psi_all, enc_sec = encode_trips(model, store, device=device, metric=None, batch_size=256)
    geom_base = compute_geometry_diagnostics(psi_all[val_end:])
    from trajmiq.core.eval import _make_quiet_pq
    import faiss
    base_pq = _make_quiet_pq(faiss, 128, 16, 8)
    base_pq.train(np.ascontiguousarray(psi_all[:train_end]))
    test = np.ascontiguousarray(psi_all[val_end:])
    mse = float(np.mean(np.sum((test - base_pq.sa_decode(base_pq.sa_encode(test))) ** 2, axis=1)))
    variance = float(np.mean(np.sum((test - test.mean(0)) ** 2, axis=1)))
    if not np.isfinite(mse) or not variance > 0:
        raise ValueError('Invalid base reconstruction or zero variance')
    rev_err = compute_hausdorff_reversal_error(model, corpus, normalizer, device=device)

    n_total = corpus.n_trajs
    test_q = np.arange(val_end, n_total, dtype=np.int64)
    all_g = np.arange(0, n_total, dtype=np.int64)

    metrics_out: Dict[str, Any] = {}
    for m in METRIC_NAMES:
        dist_mat = load_gt_distance_matrix(args.dataset, m, data_root=data_root)
        w_ch = model.gates.get_effective_channel_weights(m).detach().cpu().numpy().reshape(-1).astype(np.float32)
        z_m = np.ascontiguousarray(psi_all * w_ch[None, :], dtype=np.float32)
        sigma_mu = float(best_ck.get("sigmas", {}).get(m, 1.0))

        fp32_res = evaluate_protocol(z_m, dist_mat, test_q, all_g, sigma_mu=sigma_mu)
        ded_pq = evaluate_pq16_retrieval(z_m, dist_mat, train_end=train_end, val_end=val_end)
        wadc_pq = evaluate_shared_weighted_adc_pq16(
            psi_unweighted=psi_all,
            block_weights=w_ch.reshape(16, 8),
            dist_matrix=dist_mat,
            query_indices=test_q,
            train_end=train_end,
        )
        metrics_out[m] = {
            "fp32_hr10": float(fp32_res["HR@10"] * 100.0),
            "fp32_r10_50": float(fp32_res["R10@50"] * 100.0),
            "ded_pq16_hr10": float(ded_pq.get("PQ16_HR@10", 0.0) * 100.0),
            "ded_pq16_mse": float(ded_pq.get("PQ16_recon_mse", 0.0)),
            "shared_wadc_4bm_hr10": float(wadc_pq.get("SharedADC_HR@10", 0.0) * 100.0),
            "shared_wadc_4bm_r10_50": float(wadc_pq.get("SharedADC_R10@50", 0.0) * 100.0),
            "shared_base_mse": mse,
            "shared_base_nmse": mse / variance,
            "active_channels": int(np.count_nonzero(w_ch)),
        }
        print(
            f"[V6-RESULT arm={args.arm} m={m:9s}] FP32={metrics_out[m]['fp32_hr10']:.2f}% | "
            f"DedPQ={metrics_out[m]['ded_pq16_hr10']:.2f}% | SharedWADC(4B/m)={metrics_out[m]['shared_wadc_4bm_hr10']:.2f}%",
            flush=True,
        )

    payload = {
        "arm": args.arm,
        "dataset": args.dataset,
        "epochs": args.epochs,
        "best_epoch": int(best_ck.get("epoch", -1)),
        "train_wall_sec": float(train_sec),
        "encode_sec": float(enc_sec),
        "base_rho_off": float(geom_base.get("pq_off_block_cov_ratio", 0.0)),
        "base_effective_rank": float(geom_base.get("effective_rank", 0.0)),
        "hausdorff_reversal_err": rev_err,
        "metrics": metrics_out,
    }
    out_json = out_root / "summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[V6-DONE arm={args.arm}] rho_off={payload['base_rho_off']:.4f} rev_err={rev_err['mean_l2_err']:.6f} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
