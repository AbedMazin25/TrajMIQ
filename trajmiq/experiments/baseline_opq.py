#!/usr/bin/env python3
"""
Round-3 Experiment E1 (C2 + N1):
Evaluate ALL 9 baselines under BOTH PQ16 and OPQ16 (exact same FAISS OPQMatrix(128,16),
niter=20 protocol used by TrajMIQ, trained strictly on [0, train_end)) AND record exact
L_raw <= 256 subset HR@10 (FP32, PQ16, OPQ16) across all 12 corpus x measure cells.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


from trajmiq import baselines as rb
from trajmiq.core.eval import (
    _eval_pq_nn_ids,
    _make_quiet_opq,
    _make_quiet_pq,
    evaluate_full_split_suite,
)
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache

DEFAULT_METHODS = [
    "coord_transport",
    "coord_sw2",
    "neutraj",
    "convtraj",
    "trajcl",
    "hitjepa",
    "movsemcl",
    "simformer",
    "trajgat",
]


def _eval_pq_opq_and_subset(
    z_all: np.ndarray,
    dist_matrix: np.ndarray,
    raw_lengths: np.ndarray,
    train_end: int,
    val_end: int,
) -> Dict[str, Any]:
    import faiss

    z_f32 = np.ascontiguousarray(z_all, dtype=np.float32)
    n_total, d = z_f32.shape
    q_all = np.arange(val_end, n_total, dtype=np.int64)
    q_short = q_all[raw_lengths[q_all] <= 256]
    k_search = min(51, n_total)

    # 1. Exact FP32 on L_raw <= 256 subset (and full test)
    idx_flat = faiss.IndexFlatL2(d)
    idx_flat.add(z_f32)
    _, nn_flat_all = idx_flat.search(z_f32[q_all], k_search)
    _, nn_flat_short = idx_flat.search(z_f32[q_short], k_search)
    m_flat_all = _eval_pq_nn_ids(nn_flat_all, q_all, dist_matrix, n_total, prefix="FP32_")
    m_flat_short = _eval_pq_nn_ids(nn_flat_short, q_short, dist_matrix, n_total, prefix="FP32_short_")

    # 2. Aligned PQ16 (trained strictly on [0, train_end))
    pq = _make_quiet_pq(faiss, d, 16, 8)
    pq.train(z_f32[:train_end])
    pq.add(z_f32)
    _, nn_pq_all = pq.search(z_f32[q_all], k_search)
    _, nn_pq_short = pq.search(z_f32[q_short], k_search)
    recon_pq = pq.sa_decode(pq.sa_encode(z_f32[q_all]))
    mse_pq = float(np.mean(np.sum((z_f32[q_all] - recon_pq) ** 2, axis=1)))
    m_pq_all = _eval_pq_nn_ids(nn_pq_all, q_all, dist_matrix, n_total, prefix="PQ16_")
    m_pq_short = _eval_pq_nn_ids(nn_pq_short, q_short, dist_matrix, n_total, prefix="PQ16_short_")

    # 3. OPQ16 (exact same OPQMatrix(128,16), niter=20 as TrajMIQ, strictly on [0, train_end))
    opq = _make_quiet_opq(faiss, d, 16, 8)
    t0 = time.perf_counter()
    opq.train(z_f32[:train_end])
    opq_train_sec = time.perf_counter() - t0
    opq.add(z_f32)
    _, nn_opq_all = opq.search(z_f32[q_all], k_search)
    _, nn_opq_short = opq.search(z_f32[q_short], k_search)
    recon_opq = opq.sa_decode(opq.sa_encode(z_f32[q_all]))
    mse_opq = float(np.mean(np.sum((z_f32[q_all] - recon_opq) ** 2, axis=1)))
    m_opq_all = _eval_pq_nn_ids(nn_opq_all, q_all, dist_matrix, n_total, prefix="OPQ16_")
    m_opq_short = _eval_pq_nn_ids(nn_opq_short, q_short, dist_matrix, n_total, prefix="OPQ16_short_")

    return {
        "n_test_total": int(len(q_all)),
        "n_test_le256": int(len(q_short)),
        "frac_test_gt256": float(1.0 - len(q_short) / max(1, len(q_all))),
        "FP32": m_flat_all,
        "FP32_le256": m_flat_short,
        "PQ16": {**m_pq_all, "recon_mse": mse_pq},
        "PQ16_le256": m_pq_short,
        "OPQ16": {**m_opq_all, "recon_mse": mse_opq, "train_sec": float(opq_train_sec)},
        "OPQ16_le256": m_opq_short,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["porto", "tdrive", "geolife"])
    ap.add_argument("--metrics", nargs="+", default=["hausdorff", "dtw", "frechet", "erp"])
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="results/r3_baseline_opq")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_end, val_end, embed_dim = 6000, 7000, 128

    corpus, normalizer, store, ct128 = prepare_or_load_dataset_cache(
        dataset=args.dataset,
        data_root=Path(args.data_dir),
        train_end=train_end,
        max_len=256,
        coord_only=True,
    )
    raw_lengths = np.diff(corpus.offsets).astype(np.int64)
    aux_np = rb.build_spatial_aux_features(store)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for metric in [m.lower() for m in args.metrics]:
        dist_mat = load_gt_distance_matrix(args.dataset, metric, Path(args.data_dir))
        for method in args.methods:
            tag = f"{method}_{args.dataset}_{metric}_s{args.seed}"
            out_path = out_root / f"{tag}.json"
            if args.skip_existing and out_path.exists():
                print(f"[SKIP] {out_path}", flush=True)
                continue

            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            t0 = time.perf_counter()

            rng = np.random.default_rng(42)
            ra = rng.integers(0, train_end, size=40000)
            rb_i = rng.integers(0, train_end, size=40000)
            neq = ra != rb_i
            vals = dist_mat[ra[neq], rb_i[neq]]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            sigma_mu = float(np.median(vals)) if vals.size > 0 else 1.0

            if method == "coord_sw2":
                z_raw = rb.compute_coord_sw2_embeddings(store, normalizer, n_dirs=16, n_quantiles=8, seed=args.seed)
                d_tr = np.linalg.norm(z_raw[ra[neq][:5000]] - z_raw[rb_i[neq][:5000]], axis=1)
                z_all = (z_raw * float(np.median(vals[:5000]) / max(np.median(d_tr) * sigma_mu, 1e-8))).astype(np.float32)
            elif method == "coord_transport":
                z_raw = ct128.copy()
                d_tr = np.linalg.norm(z_raw[ra[neq][:5000]] - z_raw[rb_i[neq][:5000]], axis=1)
                z_all = (z_raw * float(np.median(vals[:5000]) / max(np.median(d_tr) * sigma_mu, 1e-8))).astype(np.float32)
            else:
                if method == "neutraj":
                    model = rb.NeuTrajBaseline(embed_dim=embed_dim).to(device)
                elif method == "trajgat":
                    model = rb.TrajGATBaseline(n_qtree_cells=int(aux_np["n_qtree_cells"]), embed_dim=embed_dim).to(device)
                elif method == "trajcl":
                    model = rb.TrajCLBaseline(embed_dim=embed_dim).to(device)
                    rb.pretrain_contrastive_baseline(model, "trajcl", store, aux_np, train_end, device, epochs=20, seed=args.seed)
                elif method == "convtraj":
                    model = rb.ConvTrajBaseline(embed_dim=embed_dim).to(device)
                elif method == "simformer":
                    model = rb.SIMformerBaseline(embed_dim=embed_dim).to(device)
                elif method == "hitjepa":
                    model = rb.HiTJEPABaseline(embed_dim=embed_dim).to(device)
                    rb.pretrain_contrastive_baseline(model, "hitjepa", store, aux_np, train_end, device, epochs=20, seed=args.seed)
                elif method == "movsemcl":
                    model = rb.MovSemCLBaseline(embed_dim=embed_dim).to(device)
                    rb.pretrain_contrastive_baseline(model, "movsemcl", store, aux_np, train_end, device, epochs=20, seed=args.seed)
                else:
                    raise ValueError(method)

                z_all, sigma_mu, _ = rb.train_supervised_baseline(
                    model=model,
                    method=method,
                    store=store,
                    aux_np=aux_np,
                    dist_matrix=dist_mat,
                    train_end=train_end,
                    val_end=val_end,
                    device=device,
                    epochs=25,
                    seed=args.seed,
                )

            res = _eval_pq_opq_and_subset(z_all, dist_mat, raw_lengths, train_end, val_end)
            payload = {
                "run_id": tag,
                "method": method,
                "dataset": args.dataset,
                "metric": metric,
                "seed": args.seed,
                "wall_sec": float(time.perf_counter() - t0),
                **res,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(
                f"[OPQ {tag}] ({payload['wall_sec']:.1f}s) "
                f"FP32={res['FP32']['FP32_HR@10']*100:.2f}% "
                f"PQ16={res['PQ16']['PQ16_HR@10']*100:.2f}% "
                f"OPQ16={res['OPQ16']['OPQ16_HR@10']*100:.2f}% "
                f"| L<=256 FP32={res['FP32_le256']['FP32_short_HR@10']*100:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
