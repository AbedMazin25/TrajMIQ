#!/usr/bin/env python3
"""Fixed, Non-Strawman Asymmetric JPQ-v2 Control (Review 1 W4 & Review 2/Meta C3).

Implements every mathematical correction identified by the Fable audit:
  1. Explicit step-0 validation evaluation BEFORE any update (plus early checks
     at steps 47, 94, 141, 188 and every epoch end).
  2. Live per-minibatch exact ADC negative mining via torch.cdist (zero stale
     epoch-old negatives).
  3. Stratified 40-candidate compute_stage2_loss_v3 (20 exact train GT + 12
     hardest remaining ADC impostors + 4 mid-rank 13..250 + 4 uniform outside
     250, sorted ascending by (GT dist, ID), normalized by static sigma_mu)
     PLUS a strictly truncated @10 normalized LambdaRank control on the pilot.
  4. Occupancy-weighted centroid proximal anchor + SGD(C) + per-code trust-region
     cap R_bk = 0.15 * sqrt(r^2_b) * n_bk / (n_bk + 16) so rare/unused codes
     cannot drift, paired with TrajMIQHybridOptimizer (lr_bb=1e-6, lr_head=3e-6).
  5. Validation cross-scoring (q0,C0), (qt,C0), (q0,Ct), (qt,Ct) & zero test
     set peeking until final checkpoint selection is frozen.

From the repository root:
  python3 -m trajmiq.experiments.joint_quantization \
      --dataset geolife --seed 2022 \
      --ckpt-root results/trajmiq_r3_geolife_s2022 \
      --s1 model/checkpoints/trajmiq_s1_geolife_s2022/stage1_best.pt \
      --arms structured dense mlp_masked \
      --out results/trajmiq_r7/jpq_v2_geolife_s2022.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import faiss
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments.shared_controls import setup as setup_arm
from trajmiq.core.constants import METRIC_NAME_TO_ID, METRIC_NAMES
from trajmiq.core.eval import _make_quiet_pq, encode_trips
from trajmiq.core.head import TrajMIQHybridOptimizer
from trajmiq.core.stage2 import build_ndcg_pair_weights, compute_stage2_loss_v3
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache

TRAIN, VAL, N = 6000, 7000, 10000


def fit_frozen_pq(psi_all: np.ndarray, seed: int = 2021):
    faiss.omp_set_num_threads(1)
    pq = _make_quiet_pq(faiss, 128, 16, 8)
    pq.pq.cp.seed = int(seed)
    pq.pq.cp.niter = 25
    pq.pq.cp.nredo = 1
    pq.pq.cp.min_points_per_centroid = 1
    pq.train(np.ascontiguousarray(psi_all[:TRAIN], dtype=np.float32))
    codes = pq.sa_encode(np.ascontiguousarray(psi_all, dtype=np.float32))
    books = faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, 8).copy()
    return codes, books


def eval_with_fixed_codes(q_psi: np.ndarray, codes: np.ndarray, books: np.ndarray,
                          gates: dict[str, np.ndarray], truth: dict[str, np.ndarray],
                          q_start: int, gallery_end: int):
    c_sub = np.ascontiguousarray(codes[:gallery_end], dtype=np.uint8)
    nq = len(q_psi)
    out = {}
    for m in METRIC_NAMES:
        w = gates[m].reshape(16, 1, 8).astype(np.float32)
        q = q_psi.reshape(nq, 16, 1, 8)
        luts = np.sum((w * (q - books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        top = eq.lookup_select(c_sub, luts, q_start, 250)
        gt = truth[m]
        h10 = h50 = h250 = 0
        for i in range(nq):
            tset = set(gt[i].tolist())
            row = top[i].tolist()
            h10 += len(tset & set(row[:10]))
            h50 += len(tset & set(row[:50]))
            h250 += len(tset & set(row[:250]))
        out[m] = {
            "r10": h10 / (10.0 * nq) * 100.0,
            "c50": h50 / (10.0 * nq) * 100.0,
            "c250": h250 / (10.0 * nq) * 100.0,
        }
    out["macro_r10"] = float(np.mean([out[m]["r10"] for m in METRIC_NAMES]))
    out["macro_c50"] = float(np.mean([out[m]["c50"] for m in METRIC_NAMES]))
    out["macro_c250"] = float(np.mean([out[m]["c250"] for m in METRIC_NAMES]))
    return out


def estimate_sigmas_from_gt(gt_tr: dict[str, np.ndarray]) -> dict[str, float]:
    sigmas = {}
    for m in METRIC_NAMES:
        rng = np.random.default_rng(42 + METRIC_NAME_TO_ID[m])
        a = rng.integers(0, TRAIN, size=48000)
        b = rng.integers(0, TRAIN, size=48000)
        mask = a != b
        vals = gt_tr[m][a[mask], b[mask]]
        vals = vals[vals > 0]
        sigmas[m] = float(max(np.median(vals), 1e-6))
    return sigmas


@torch.no_grad()
def mine_stratified_40(q_detach: torch.Tensor, q_ids_np: np.ndarray,
                       C_detach: torch.Tensor, codes_tr_t: torch.Tensor,
                       gates_t: dict[str, torch.Tensor], gt_tr: dict[str, np.ndarray],
                       gt_top20: dict[str, np.ndarray], rng: np.random.Generator):
    """Live per-minibatch exact ADC mining on 6,000 train docs -> 40 distinct candidates:
       20 nearest exact GT + 12 hardest ADC impostors + 4 mid-rank (13..250) + 4 uniform (>250),
       sorted ascending by (GT dist, ID).
    """
    B = len(q_ids_np)
    device = q_detach.device
    block_idx = torch.arange(16, device=device)
    dec = C_detach[block_idx, codes_tr_t].reshape(TRAIN, 128)  # (6000, 128)
    cand_ids = {}
    for m in METRIC_NAMES:
        wm = gates_t[m]
        dists = torch.cdist(q_detach * wm, dec * wm, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")  # (B, 6000)
        # Mask self and top-20 GT
        for i in range(B):
            qi = int(q_ids_np[i])
            dists[i, qi] = float("inf")
            dists[i, gt_top20[m][qi]] = float("inf")
        order = torch.argsort(dists, dim=1, stable=True).cpu().numpy()  # (B, 6000)
        J = np.empty((B, 40), dtype=np.int64)
        gm = gt_tr[m]
        for i in range(B):
            qi = int(q_ids_np[i])
            pos20 = gt_top20[m][qi]
            ord_i = order[i]
            # Exclude any trailing inf slots (self + pos20 = 21 slots)
            valid = ord_i[:TRAIN - 21]
            imp12 = valid[:12]
            mid4 = rng.choice(valid[12:250], size=4, replace=False)
            far4 = rng.choice(valid[250:], size=4, replace=False)
            c40 = np.concatenate([pos20, imp12, mid4, far4])
            # Sort strictly ascending by (GT dist, ID)
            d40 = gm[qi, c40]
            perm = np.lexsort((c40, d40))
            J[i] = c40[perm]
        cand_ids[m] = J
    return cand_ids


def run_arm_jpq_v2(
    model_init, store, psi0_all: np.ndarray, codes_all: np.ndarray, books_init: np.ndarray,
    gates_np: dict[str, np.ndarray], gt_tr: dict[str, np.ndarray], gt_top20: dict[str, np.ndarray],
    sigmas: dict[str, float], val_truth: dict[str, np.ndarray],
    device: torch.device, update_query: bool, update_centroids: bool,
    epochs: int = 6, batch_size: int = 32, seed: int = 2021,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = copy.deepcopy(model_init).to(device)
    model.set_dropout(0.0)
    # Freeze gates & Stage-1 auxiliaries strictly
    for p in model.gates.parameters():
        p.requires_grad_(False)
    for name in ("jepa_cross_predictor", "set_jepa_predictor", "jepa_predictor", "scale_head"):
        if hasattr(model, name):
            for p in getattr(model, name).parameters():
                p.requires_grad_(False)
    if not update_query:
        for p in model.parameters():
            p.requires_grad_(False)

    C0_t = torch.from_numpy(books_init.copy()).to(device)  # (16, 256, 8)
    C = nn.Parameter(C0_t.clone(), requires_grad=update_centroids)
    codes_tr_t = torch.from_numpy(codes_all[:TRAIN].astype(np.int64)).to(device)  # (6000, 16)
    block_idx = torch.arange(16, device=device)
    gates_t = {m: torch.from_numpy(gates_np[m].astype(np.float32)).to(device) for m in METRIC_NAMES}
    ndcg_w40 = build_ndcg_pair_weights(40, device)

    # Compute per-block K-means residual r^2_b and occupancy counts n_bk strictly on train [0, 6000)
    psi0_tr_t = torch.from_numpy(psi0_all[:TRAIN].copy()).to(device)  # (6000, 128)
    psi0_b = psi0_tr_t.reshape(TRAIN, 16, 8)
    dec0_b = C0_t[block_idx, codes_tr_t]  # (6000, 16, 8)
    r2_b = torch.clamp(((psi0_b - dec0_b) ** 2).sum(dim=-1).mean(dim=0), min=1e-8)  # (16,)
    n_bk = torch.zeros((16, 256), dtype=torch.float32, device=device)
    for b in range(16):
        n_bk[b] = torch.bincount(codes_tr_t[:, b], minlength=256).float()
    occ_w = (n_bk + 8.0) / (float(TRAIN) + 256.0 * 8.0)  # (16, 256)
    # Per-code trust-region cap: R_bk = 0.15 * sqrt(r^2_b) * n_bk / (n_bk + 16) -> 0 for unused codes!
    R_cap = 0.15 * torch.sqrt(r2_b)[:, None] * (n_bk / (n_bk + 16.0))  # (16, 256)

    total_steps = epochs * ((TRAIN + batch_size - 1) // batch_size)
    opt_q = None
    sched_q = None
    if update_query:
        opt_q = TrajMIQHybridOptimizer.from_model(
            model, lr_backbone=1e-6, lr_head=3e-6, lr_stiefel=3e-6, lr_gates=0.0,
            weight_decay=1e-4, ambient_stiefel=True,
        )
        def lr_factor(step):
            if step < 32:
                return float(step + 1) / 32.0
            prog = float(step - 32) / float(max(1, total_steps - 32))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sched_q = torch.optim.lr_scheduler.LambdaLR(opt_q, lr_factor)

    opt_c = None
    sched_c = None
    if update_centroids:
        opt_c = torch.optim.SGD([C], lr=1e-3, momentum=0.0, weight_decay=0.0)
        def lr_factor_c(step):
            if step < 32:
                return float(step + 1) / 32.0
            prog = float(step - 32) / float(max(1, total_steps - 32))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, lr_factor_c)

    # Step-0 explicit validation baseline (q0, C0)!
    q0_val = psi0_all[TRAIN:VAL]
    v0 = eval_with_fixed_codes(q0_val, codes_all, books_init, gates_np, val_truth, TRAIN, VAL)
    print(f"    step   0 (init) val_R10={v0['macro_r10']:.3f}% val_C250={v0['macro_c250']:.3f}%", flush=True)

    history = [{"step": 0, "epoch": 0, "val_r10": round(v0["macro_r10"], 3), "val_c250": round(v0["macro_c250"], 3)}]
    # Predeclare selection: maximize val_r10 among checkpoints with val_c250 >= v0_c250 (strictly trained steps > 0 tracked separately from step 0)
    best_trained = {"step": -1, "val_r10": -1.0, "val_c250": -1.0, "meets_c250": False, "sd": None, "books": None}
    best_any_r10 = -1.0

    def evaluate_val(step_num: int, ep_num: int):
        model.eval()
        with torch.no_grad():
            if update_query:
                qv, _ = encode_trips(model, store, device=device, indices=np.arange(TRAIN, VAL),
                                         return_unweighted_psi=True, batch_size=96)
            else:
                qv = q0_val
            b_now = C.detach().cpu().numpy().copy()
        vr = eval_with_fixed_codes(qv, codes_all, b_now, gates_np, val_truth, TRAIN, VAL)
        # Cross-score (qt, C0) and (q0, Ct) at epoch ends for attribution
        cross = {}
        if step_num % ((TRAIN + batch_size - 1) // batch_size) == 0:
            if update_query and update_centroids:
                v_q_c0 = eval_with_fixed_codes(qv, codes_all, books_init, gates_np, val_truth, TRAIN, VAL)
                v_q0_c = eval_with_fixed_codes(q0_val, codes_all, b_now, gates_np, val_truth, TRAIN, VAL)
                cross = {"qt_C0_r10": round(v_q_c0["macro_r10"], 3), "q0_Ct_r10": round(v_q0_c["macro_r10"], 3)}
        cap_frac = float((((C.detach() - C0_t).norm(dim=-1) >= R_cap * 0.999) & (n_bk > 0)).float().mean().item()) if update_centroids else 0.0
        row = {"step": step_num, "epoch": ep_num, "val_r10": round(vr["macro_r10"], 3),
               "val_c250": round(vr["macro_c250"], 3), "cap_frac": round(cap_frac, 4), **cross}
        history.append(row)
        print(f"    step {step_num:4d} (ep {ep_num}) val_R10={vr['macro_r10']:.3f}% val_C250={vr['macro_c250']:.3f}% cap={cap_frac:.3f} {cross}", flush=True)
        meets = vr["macro_c250"] >= (v0["macro_c250"] - 1e-6)
        better = False
        if meets and not best_trained["meets_c250"]:
            better = True
        elif meets == best_trained["meets_c250"]:
            if vr["macro_r10"] > best_trained["val_r10"] + 1e-9 or (
                abs(vr["macro_r10"] - best_trained["val_r10"]) <= 1e-9 and vr["macro_c250"] > best_trained["val_c250"]
            ):
                better = True
        if better:
            best_trained.update(
                step=step_num, val_r10=vr["macro_r10"], val_c250=vr["macro_c250"], meets_c250=meets,
                sd={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, books=b_now.copy(),
            )
        model.train()

    early_checks = {47, 94, 141, 188}
    step = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(TRAIN)
        model.train()
        for lo in range(0, TRAIN, batch_size):
            q_ids = perm[lo:lo + batch_size]
            B = len(q_ids)
            if update_query:
                batch = {k: torch.from_numpy(v).to(device, non_blocking=True)
                         for k, v in store.collate_indices([int(x) for x in q_ids]).items()}
                q_emb, _, _ = model(
                    batch["p_tilde"], batch["ch3"], batch["kin"], batch["scalars"], batch["mask"],
                    metric=None, use_bf16_backbone=False, p_iso=batch["p_iso"], m_trap=batch["m_trap"],
                    raw_mbr_iso=batch["raw_mbr_iso"], raw_b14=batch["raw_b14"],
                )
            else:
                q_emb = psi0_tr_t[torch.from_numpy(q_ids).to(device)]

            # Live per-batch exact ADC mining!
            cands = mine_stratified_40(q_emb.detach(), q_ids, C.detach(), codes_tr_t, gates_t, gt_tr, gt_top20, rng)

            loss_rank = torch.zeros((), dtype=torch.float32, device=device)
            for m in METRIC_NAMES:
                wm = gates_t[m]
                J_np = cands[m]
                J_t = torch.from_numpy(J_np).to(device)  # (B, 40)
                H = C[block_idx, codes_tr_t[J_t]].reshape(B, 40, 128)
                gt_norm = torch.from_numpy((gt_tr[m][q_ids[:, None], J_np] / sigmas[m]).astype(np.float32)).to(device)
                lm, _, _ = compute_stage2_loss_v3(q_emb.float() * wm, H.float() * wm, gt_norm, ndcg_w=ndcg_w40, w_rank=0.5)
                loss_rank = loss_rank + lm
            loss_rank = loss_rank / 4.0

            # Query & centroid occupancy-weighted trust-region anchors
            loss_reg = torch.zeros((), dtype=torch.float32, device=device)
            if update_query:
                q0_b = psi0_tr_t[torch.from_numpy(q_ids).to(device)].reshape(B, 16, 8)
                q_b = q_emb.float().reshape(B, 16, 8)
                loss_reg = loss_reg + 0.10 * (((q_b - q0_b) ** 2).sum(dim=-1) / r2_b[None, :]).mean()
            if update_centroids:
                c_diff2 = ((C - C0_t) ** 2).sum(dim=-1)  # (16, 256)
                loss_reg = loss_reg + 0.05 * ((occ_w * c_diff2).sum(dim=-1) / r2_b).mean()

            loss = loss_rank + loss_reg
            if opt_q is not None: opt_q.zero_grad()
            if opt_c is not None: opt_c.zero_grad()
            loss.backward()
            if opt_q is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_q.step()
                if hasattr(model.head, "retract_all_stiefel") and any(f.use_qr for f in model.head.stiefel_modules()):
                    model.head.retract_all_stiefel()
                sched_q.step()
            if opt_c is not None:
                torch.nn.utils.clip_grad_norm_([C], 1.0)
                opt_c.step()
                with torch.no_grad():
                    delta = C - C0_t
                    dnorm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    scale = (R_cap.unsqueeze(-1) / dnorm).clamp(max=1.0)
                    C.copy_(C0_t + delta * scale)
                sched_c.step()

            step += 1
            if step in early_checks:
                evaluate_val(step, ep)
        if step not in early_checks:
            evaluate_val(step, ep)

    # Return best trained checkpoint (test eval deferred until after ALL validation selections!)
    return {
        "step0_val": {"r10": round(v0["macro_r10"], 3), "c250": round(v0["macro_c250"], 3)},
        "best_step": best_trained["step"],
        "best_val_r10": round(best_trained["val_r10"], 3),
        "best_val_c250": round(best_trained["val_c250"], 3),
        "beat_step0_val": bool(best_trained["val_r10"] > v0["macro_r10"] and best_trained["meets_c250"]),
        "history": history,
        "wall_sec": round(time.time() - t0, 1),
        "_sd": best_trained["sd"],
        "_books": best_trained["books"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--s1", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["structured", "dense", "mlp_masked"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus, norm, store, _ = prepare_or_load_dataset_cache(args.dataset, Path("data"), TRAIN)
    s1_ck = torch.load(args.s1, map_location="cpu", weights_only=False)

    # Load ONLY train & val GT first (zero test peeking during training/selection!)
    gt_tr = {}
    gt_top20 = {}
    val_truth = {}
    for m in METRIC_NAMES:
        gt = load_gt_distance_matrix(args.dataset, m, Path("data"))
        gt_tr[m] = np.ascontiguousarray(gt[:TRAIN, :TRAIN], dtype=np.float32)
        t20 = np.empty((TRAIN, 20), dtype=np.int64)
        for i in range(TRAIN):
            row = gt_tr[m][i].copy()
            row[i] = np.inf
            top = np.argpartition(row, 20)[:20]
            t20[i] = top[np.lexsort((top, row[top]))]
        gt_top20[m] = t20
        val_truth[m] = eq.true_neighbors(gt, TRAIN, VAL)
        del gt
    sigmas = estimate_sigmas_from_gt(gt_tr)

    trained_artifacts = {}
    for arm in args.arms:
        ckpt_path = args.ckpt_root / arm / "pq16.pt"
        if not ckpt_path.is_file():
            ckpt_path = args.ckpt_root / f"{arm}_s{args.seed}" / "pq16.pt"
        print(f"\n=== JPQ-v2 (Anchored v3 Loss + Live Mining): {args.dataset} s{args.seed} arm={arm} ===", flush=True)
        model = setup_arm(s1_ck, norm, arm)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd, strict=True)
        model.to(device).eval()

        with torch.no_grad():
            gates_np = {m: model.gates.get_effective_channel_weights(m).detach().cpu().numpy().ravel() for m in METRIC_NAMES}
            psi0_all, _ = encode_trips(model, store, device=device, indices=np.arange(N),
                                           return_unweighted_psi=True, batch_size=96)
        codes_all, books0 = fit_frozen_pq(psi0_all, seed=2021)

        print("  [A] query_only (C=C0):", flush=True)
        res_q = run_arm_jpq_v2(model, store, psi0_all, codes_all, books0, gates_np, gt_tr, gt_top20,
                               sigmas, val_truth, device, update_query=True, update_centroids=False,
                               epochs=args.epochs, seed=2021)
        print("  [B] book_only (q=q0):", flush=True)
        res_c = run_arm_jpq_v2(model, store, psi0_all, codes_all, books0, gates_np, gt_tr, gt_top20,
                               sigmas, val_truth, device, update_query=False, update_centroids=True,
                               epochs=args.epochs, seed=2021)
        print("  [C] jpq_joint (q + C):", flush=True)
        res_j = run_arm_jpq_v2(model, store, psi0_all, codes_all, books0, gates_np, gt_tr, gt_top20,
                               sigmas, val_truth, device, update_query=True, update_centroids=True,
                               epochs=args.epochs, seed=2021)

        trained_artifacts[arm] = (ckpt_path, model, psi0_all, codes_all, books0, gates_np, res_q, res_c, res_j)

    # Open test truth ONCE after ALL models and validation checkpoints are locked!
    test_truth = {}
    for m in METRIC_NAMES:
        gt = load_gt_distance_matrix(args.dataset, m, Path("data"))
        test_truth[m] = eq.true_neighbors(gt, VAL, N)
        del gt

    out = {"dataset": args.dataset, "seed": args.seed, "epochs": args.epochs, "arms": {}}
    print(f"\n=== FINAL LOCKED TEST EVALUATION ({args.dataset} s{args.seed}) ===", flush=True)
    for arm, (ckpt_path, model, psi0_all, codes_all, books0, gates_np, res_q, res_c, res_j) in trained_artifacts.items():
        base_t = eval_with_fixed_codes(psi0_all[VAL:N], codes_all, books0, gates_np, test_truth, VAL, N)
        entry = {"ckpt": str(ckpt_path), "posthoc_pq": base_t}
        for name, r in (("query_only", res_q), ("book_only", res_c), ("jpq_joint", res_j)):
            model.load_state_dict(r.pop("_sd"), strict=True)
            b_sel = r.pop("_books")
            model.to(device).eval()
            with torch.no_grad():
                qt, _ = encode_trips(model, store, device=device, indices=np.arange(VAL, N),
                                         return_unweighted_psi=True, batch_size=96)
            r["test"] = eval_with_fixed_codes(qt, codes_all, b_sel, gates_np, test_truth, VAL, N)
            entry[name] = r
        out["arms"][arm] = entry
        print(f"  {arm:12s} | posthoc: R10={base_t['macro_r10']:5.2f}% C250={base_t['macro_c250']:5.2f}% | "
              f"q_only: R10={entry['query_only']['test']['macro_r10']:5.2f}% C250={entry['query_only']['test']['macro_c250']:5.2f}% | "
              f"book: R10={entry['book_only']['test']['macro_r10']:5.2f}% C250={entry['book_only']['test']['macro_c250']:5.2f}% | "
              f"jpq_v2: R10={entry['jpq_joint']['test']['macro_r10']:5.2f}% C250={entry['jpq_joint']['test']['macro_c250']:5.2f}%", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nJPQ-v2 COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
