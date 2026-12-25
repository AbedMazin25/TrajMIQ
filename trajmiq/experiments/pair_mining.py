#!/usr/bin/env python3
"""
Round-3 Experiment E3 (A3):
Equal-Oracle-Budget Random-Pair vs. Active Co-Mining Ablation on Porto-10K (all 4 measures).
Replaces Sources 1--4 of mine_subquadratic_candidates with uniform random D_train candidates
at the EXACT same k_candidates=64 oracle budget per anchor (same 4-layer fast-tier architecture,
same Stage-1 checkpoint, same 35 Stage-2 epochs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch


import trajmiq.stage2 as s2_mod
from trajmiq.core.eval import evaluate_full_split_suite
from trajmiq.core.head import TrajMIQModel
from trajmiq.core.stage1 import train_stage1
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache


def _random_equal_budget_miner(
    raw_model: TrajMIQModel,
    store,
    oracle: s2_mod.SparsePairDistanceOracle,
    train_ids: np.ndarray,
    active_local_idx: np.ndarray,
    ct_train_vecs: Optional[np.ndarray],
    metric: str,
    device: torch.device,
    k_total: int = 64,
    use_coord_cominer: bool = True,
    seed: int = 2021,
    s1_train_vecs: Optional[np.ndarray] = None,
    exact_top_local: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Equal-oracle-budget uniform random candidate sampler (replaces active co-mining)."""
    is_directed = metric.lower() != "hausdorff"
    N_train = len(train_ids)
    A = len(active_local_idx)
    k_eff = min(k_total, max(1, (2 * N_train - 1) if is_directed else (N_train - 1)))
    rng = np.random.default_rng(seed)
    anchor_global_ids = train_ids[active_local_idx]
    cand_keys = np.empty((A, k_eff), dtype=np.int64)

    for a_i in range(A):
        a_gid = int(anchor_global_ids[a_i])
        seen = {2 * a_gid}
        picked = []
        while len(picked) < k_eff:
            r_loc = int(rng.integers(0, N_train))
            rev_f = int(rng.integers(0, 2)) if is_directed else 0
            key = 2 * int(train_ids[r_loc]) + rev_f
            if key not in seen:
                seen.add(key)
                picked.append(key)
        cand_keys[a_i] = np.asarray(picked, dtype=np.int64)

    anchor_col = np.repeat(anchor_global_ids, k_eff)
    flat_dists = oracle.query_pairs_keyed(anchor_col, cand_keys.reshape(-1)).reshape(A, k_eff)
    order = np.argsort(flat_dists, axis=1)
    rows = np.arange(A)[:, None]
    return cand_keys[rows, order], flat_dists[rows, order].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="porto")
    ap.add_argument("--metrics", nargs="+", default=["hausdorff", "dtw", "frechet", "erp"])
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument("--s1-epochs", type=int, default=50)
    ap.add_argument("--s2-epochs", type=int, default=35)
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--out-dir", type=str, default="results/r3_cominer_ablation")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_end, val_end = 6000, 7000
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_root / "ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    corpus, normalizer, store, ct128 = prepare_or_load_dataset_cache(
        dataset=args.dataset, data_root=Path(args.data_dir), train_end=train_end, max_len=256, coord_only=True
    )

    def _make_model():
        return TrajMIQModel(
            d_model=256,
            d_set=128,
            n_layers=4,
            n_heads=4,
            d_ff=768,
            embed_dim=128,
            dropout=0.0,
            r_clip=float(normalizer.r_clip),
            l0_scale=float(normalizer.l0_scale),
            l_arc0_scale=float(normalizer.l_arc0_scale),
            t0_scale=float(normalizer.t0_scale),
            v0_scale=float(normalizer.v0_scale),
            erp_gap_iso=(float(normalizer.erp_gap_iso[0]), float(normalizer.erp_gap_iso[1])),
            coord_only=True,
            v3_mode=False,
        ).to(device)

    s1_dir = ckpt_root / f"s1_{args.dataset}_s{args.seed}"
    s1_ckpt = s1_dir / "stage1_best.pt"
    if not s1_ckpt.exists():
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model_s1 = _make_model()
        s1_ckpt = train_stage1(
            model=model_s1,
            store=store,
            train_range=(0, train_end),
            val_range=(train_end, val_end),
            out_dir=s1_dir,
            device=device,
            epochs=args.s1_epochs,
            batch_size=64,
            lr=5e-4,
            seed=args.seed,
        )
    s1_state = torch.load(s1_ckpt, map_location="cpu")

    orig_miner = s2_mod.mine_subquadratic_candidates
    summary = {}
    for metric in [m.lower() for m in args.metrics]:
        dist_mat = load_gt_distance_matrix(args.dataset, metric, Path(args.data_dir))
        for arm in ["random_equal_budget", "active_cominer"]:
            tag = f"{arm}_{args.dataset}_{metric}_s{args.seed}"
            out_json = out_root / f"{tag}.json"
            if out_json.exists():
                summary[tag] = json.load(open(out_json))
                print(f"[SKIP] {tag}", flush=True)
                continue

            s2_mod.mine_subquadratic_candidates = (
                _random_equal_budget_miner if arm == "random_equal_budget" else orig_miner
            )
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            t0 = time.perf_counter()
            model = _make_model()
            model.load_state_dict(s1_state["model"] if "model" in s1_state else s1_state, strict=False)
            run_ckpt_dir = ckpt_root / tag
            best_pt = s2_mod.train_stage2(
                model=model,
                corpus=corpus,
                store=store,
                metric=metric,
                train_range=(0, train_end),
                val_range=(train_end, val_end),
                out_dir=run_ckpt_dir,
                device=device,
                stage1_ckpt_hash="r3_s1",
                epochs=args.s2_epochs,
                anchors_per_step=48,
                u_grad_cap=128,
                k_candidates=64,
                refresh_every=5,
                seed=args.seed,
            )
            best_ckpt = torch.load(best_pt, map_location="cpu")
            model.load_state_dict(best_ckpt["model"] if "model" in best_ckpt else best_ckpt, strict=False)
            sigma_mu = float(best_ckpt.get("sigma_mu", 1.0))
            oracle_calls = int(best_ckpt.get("oracle_calls", 0))
            n_pairs_max = train_end * (train_end - 1) // 2
            z_all = s2_mod.encode_corpus_subset(model, store, np.arange(len(corpus)), device=device, metric=metric)
            ev = evaluate_full_split_suite(
                embeddings=z_all,
                dist_matrix=dist_mat,
                train_end=train_end,
                val_end=val_end,
                sigma_mu=sigma_mu,
                include_pq16=True,
                return_per_query_test=False,
            )
            payload = {
                "run_id": tag,
                "arm": arm,
                "dataset": args.dataset,
                "metric": metric,
                "wall_sec": float(time.perf_counter() - t0),
                "oracle_calls": oracle_calls,
                "oracle_fraction_of_n2": float(oracle_calls / max(1, n_pairs_max)),
                "FP32_HR@10": float(ev["test_vs_all"]["HR@10"]),
                "FP32_R10@50": float(ev["test_vs_all"]["R10@50"]),
                "PQ16_HR@10": float(ev["pq16_test_vs_all"]["PQ16_HR@10"]),
            }
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            summary[tag] = payload
            print(
                f"[COMINER {tag}] ({payload['wall_sec']:.1f}s) "
                f"oracle={payload['oracle_calls']} ({payload['oracle_fraction_of_n2']*100:.2f}%) "
                f"FP32={payload['FP32_HR@10']*100:.2f}% PQ16={payload['PQ16_HR@10']*100:.2f}%",
                flush=True,
            )

    with open(out_root / "cominer_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[EXP E3 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
