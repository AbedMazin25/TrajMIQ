#!/usr/bin/env python3
"""Non-strawman CIKM-2021 JPQ-style joint query-encoder + PQ-centroid control.

Directly addresses Review 1 W4 and Review 2/Meta C3:
  2x2 (+ query-only continuation control) across:
    Layouts: structured, dense (unrestricted pre-gate mixing), mlp_masked (replaced head)
    Treatments:
      (1) posthoc_pq       : untouched PQ-selected Stage-2 checkpoint + K-means C0
      (2) query_only_cont  : 6-epoch query-encoder continuation with fixed C0 & k0(d)
      (3) jpq_joint        : 6-epoch joint query-encoder + PQ-centroid C optimization
                             with frozen document assignments k0(d), current-ADC
                             200-hard-negative mining, and LambdaRank |dNDCG@10| loss.

From the repository root:
  python3 -m trajmiq.experiments.joint_quantization_pilot \
      --dataset geolife --seed 2022 \
      --ckpt-root results/trajmiq_r3_geolife_s2022 \
      --s1 model/checkpoints/trajmiq_s1_geolife_s2022/stage1_best.pt \
      --arms structured dense mlp_masked \
      --out results/trajmiq_r7/jpq_geolife_s2022.json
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
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.eval import _make_quiet_pq, encode_trips
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache

TRAIN, VAL, N = 6000, 7000, 10000


def fit_frozen_pq(psi_all: np.ndarray, seed: int = 2021):
    pq = _make_quiet_pq(faiss, 128, 16, 8)
    pq.pq.cp.seed = int(seed)
    pq.train(np.ascontiguousarray(psi_all[:TRAIN], dtype=np.float32))
    codes = pq.sa_encode(np.ascontiguousarray(psi_all, dtype=np.float32))
    books = faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, 8).copy()
    return codes, books


def eval_with_fixed_codes(q_psi: np.ndarray, codes: np.ndarray, books: np.ndarray,
                          gates: dict[str, np.ndarray], truth: dict[str, np.ndarray],
                          q_start: int, gallery_end: int):
    """Evaluate asymmetric query vectors against fixed codes + (possibly updated) books."""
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


def verify_lut_vs_hard_decode(q_psi: np.ndarray, codes: np.ndarray, books: np.ndarray,
                              gates: dict[str, np.ndarray], q_start: int):
    """Exactness check: verify LUT top-10 matches explicit hard-decoded centroid L2 on 16 probes."""
    dec = np.empty((len(codes), 128), dtype=np.float32)
    for b in range(16):
        dec[:, b * 8:(b + 1) * 8] = books[b][codes[:, b]]
    for m in METRIC_NAMES:
        w = gates[m].astype(np.float32)
        q16 = q_psi[:16]
        luts = np.sum((w.reshape(16, 1, 8) * (q16.reshape(16, 16, 1, 8) - books[None])) ** 2, axis=-1, dtype=np.float32)
        top_lut = eq.lookup_select(codes, luts, q_start, 10)
        wd = dec * w[None, :]
        wq = q16 * w[None, :]
        d2 = np.sum(wd * wd, axis=1)[None, :] + np.sum(wq * wq, axis=1)[:, None] - 2.0 * (wq @ wd.T)
        for i in range(16):
            d2[i, q_start + i] = np.inf
            top_hard = np.argsort(d2[i])[:10]
            if not np.array_equal(top_lut[i], top_hard):
                # Allow 1-ULP exact score tie only if distances match to 1e-5
                s_lut = np.sort(d2[i, top_lut[i]])
                s_hard = np.sort(d2[i, top_hard])
                if not np.allclose(s_lut, s_hard, rtol=1e-4, atol=1e-5):
                    raise ValueError(f"LUT vs hard-decode mismatch on {m} probe {i}")


def lambdarank_adc_loss(scores_pos: torch.Tensor, scores_neg: torch.Tensor, idcg10: float):
    """CIKM-2021 JPQ LambdaRank pairwise logistic loss with detached |dNDCG@10| weights.
      scores_pos: (B, P=10) higher = closer (e.g. -sqrt(D^2+eps)/tau)
      scores_neg: (B, N=200)
    """
    B, P = scores_pos.shape
    Nneg = scores_neg.shape[1]
    with torch.no_grad():
        all_s = torch.cat([scores_pos, scores_neg], dim=1)  # (B, P+N)
        order = torch.argsort(all_s, dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(P + Nneg, device=all_s.device).unsqueeze(0).expand(B, -1))
        r_pos = ranks[:, :P].float()       # (B, P)
        r_neg = ranks[:, P:].float()       # (B, N)
        # Discount 1 / log2(rank + 2)
        disc_pos = 1.0 / torch.log2(r_pos + 2.0)  # (B, P)
        disc_neg = 1.0 / torch.log2(r_neg + 2.0)  # (B, N)
        # |dNDCG| for swapping a relevant doc (gain 1) with a non-relevant doc (gain 0)
        delta_ndcg = torch.abs(disc_pos.unsqueeze(2) - disc_neg.unsqueeze(1)) / idcg10  # (B, P, N)
    # Pairwise logistic loss: log(1 + exp(-(s_pos - s_neg)))
    diff = scores_pos.unsqueeze(2) - scores_neg.unsqueeze(1)  # (B, P, N)
    loss = F.softplus(-diff) * delta_ndcg
    return loss.sum(dim=(1, 2)).mean()


@torch.no_grad()
def mine_adc_hard_negatives(q_psi_batch: np.ndarray, q_ids: np.ndarray,
                            codes_tr: np.ndarray, books: np.ndarray,
                            gates_np: dict[str, np.ndarray], train_top10: dict[str, np.ndarray],
                            n_neg: int = 200) -> dict[str, np.ndarray]:
    """Scan all 6,000 training docs under current ADC without gradient to get 200 hardest negatives."""
    B = len(q_ids)
    # Decode current training centroids once for fast batched GEMM scan: (6000, 128)
    dec_tr = np.empty((TRAIN, 128), dtype=np.float32)
    for b in range(16):
        dec_tr[:, b * 8:(b + 1) * 8] = books[b][codes_tr[:, b]]
    negs = {}
    for m in METRIC_NAMES:
        w = gates_np[m].astype(np.float32)
        wd = dec_tr * w[None, :]
        wq = q_psi_batch * w[None, :]
        d2 = np.sum(wd * wd, axis=1)[None, :] + np.sum(wq * wq, axis=1)[:, None] - 2.0 * (wq @ wd.T)
        out_m = np.empty((B, n_neg), dtype=np.int64)
        for i in range(B):
            qi = int(q_ids[i])
            d2[i, qi] = np.inf
            d2[i, train_top10[m][qi]] = np.inf
            cand = np.argpartition(d2[i], n_neg)[:n_neg]
            out_m[i] = cand
        negs[m] = out_m
    return negs


def run_continuation(model_init, store, codes_all: np.ndarray, books_init: np.ndarray,
                     gates_np: dict[str, np.ndarray], train_top10: dict[str, np.ndarray],
                     val_truth: dict[str, np.ndarray], test_truth: dict[str, np.ndarray],
                     device: torch.device, update_centroids: bool,
                     epochs: int = 6, lr_q: float = 2e-5, lr_c: float = 5e-4,
                     batch_size: int = 32, seed: int = 2021):
    """Run matched 6-epoch continuation (either query-only or JPQ joint query+centroid)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = copy.deepcopy(model_init).to(device)
    model.set_dropout(0.0)
    # Freeze gates strictly (isolate query encoder + centroids)
    for p in model.gates.parameters():
        p.requires_grad_(False)

    # Learnable centroid tensor C (16, 256, 8)
    centroids = nn.Parameter(torch.from_numpy(books_init.copy()).to(device), requires_grad=update_centroids)
    codes_tr_t = torch.from_numpy(codes_all[:TRAIN].astype(np.int64)).to(device)  # (6000, 16)
    block_idx = torch.arange(16, device=device)  # (16,)

    # Measure-specific temperature tau_mu = median weighted L2 distance to train 10th neighbor
    with torch.no_grad():
        psi0, _ = encode_trips(model, store, device=device, indices=np.arange(TRAIN),
                                   return_unweighted_psi=True, batch_size=96)
        dec0 = np.empty((TRAIN, 128), dtype=np.float32)
        for b in range(16):
            dec0[:, b * 8:(b + 1) * 8] = books_init[b][codes_all[:TRAIN, b]]
        taus = {}
        for m in METRIC_NAMES:
            w = gates_np[m]
            sub = np.arange(0, TRAIN, 10)
            p10 = train_top10[m][sub, 9]
            d = np.sqrt(np.sum(((psi0[sub] - dec0[p10]) * w[None, :]) ** 2, axis=1) + 1e-8)
            taus[m] = float(max(np.median(d) * 0.25, 1e-3))

    gates_t = {m: torch.from_numpy(gates_np[m].astype(np.float32)).to(device) for m in METRIC_NAMES}
    idcg10 = float(sum(1.0 / math.log2(r + 2.0) for r in range(10)))

    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr_q, "weight_decay": 1e-4}]
    if update_centroids:
        param_groups.append({"params": [centroids], "lr": lr_c, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    total_steps = epochs * ((TRAIN + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr_q * 0.1)

    rng = np.random.default_rng(seed)

    best_val_r10 = -1.0
    best_model_sd = None
    best_books = None
    history = []

    t0 = time.time()
    for ep in range(1, epochs + 1):
        # Refresh training query vectors once per epoch for current-ADC hard-negative mining
        model.eval()
        psi_q_tr, _ = encode_trips(model, store, device=device, indices=np.arange(TRAIN),
                                       return_unweighted_psi=True, batch_size=96)
        cur_books = centroids.detach().cpu().numpy()
        perm = rng.permutation(TRAIN)
        ep_loss = 0.0
        n_batches = 0

        model.train()
        for lo in range(0, TRAIN, batch_size):
            q_ids = perm[lo:lo + batch_size]
            negs = mine_adc_hard_negatives(psi_q_tr[q_ids], q_ids, codes_all[:TRAIN], cur_books,
                                           gates_np, train_top10, n_neg=200)
            batch = {k: torch.from_numpy(v).to(device, non_blocking=True)
                     for k, v in store.collate_indices([int(x) for x in q_ids]).items()}
            q_emb, _, _ = model(
                batch["p_tilde"], batch["ch3"], batch["kin"], batch["scalars"], batch["mask"],
                metric=None, use_bf16_backbone=False, p_iso=batch["p_iso"], m_trap=batch["m_trap"],
                raw_mbr_iso=batch["raw_mbr_iso"], raw_b14=batch["raw_b14"],
            )  # (B, 128) continuous query

            loss = 0.0
            for m in METRIC_NAMES:
                wm = gates_t[m]  # (128,)
                wq = q_emb * wm.unsqueeze(0)  # (B, 128)
                pos_ids = torch.from_numpy(train_top10[m][q_ids]).to(device)  # (B, 10)
                neg_ids = torch.from_numpy(negs[m]).to(device)                # (B, 200)
                # Gather centroids for pos & neg directly from live Parameter `centroids` (16, 256, 8)
                pos_codes = codes_tr_t[pos_ids]  # (B, 10, 16)
                neg_codes = codes_tr_t[neg_ids]  # (B, 200, 16)
                # Advanced index: centroids[block_idx, codes] -> (..., 16, 8) -> reshape (..., 128)
                pos_dec = centroids[block_idx, pos_codes].reshape(len(q_ids), 10, 128) * wm.view(1, 1, 128)
                neg_dec = centroids[block_idx, neg_codes].reshape(len(q_ids), 200, 128) * wm.view(1, 1, 128)
                dp = torch.sqrt(torch.sum((wq.unsqueeze(1) - pos_dec) ** 2, dim=-1) + 1e-8)
                dn = torch.sqrt(torch.sum((wq.unsqueeze(1) - neg_dec) ** 2, dim=-1) + 1e-8)
                loss = loss + lambdarank_adc_loss(-dp / taus[m], -dn / taus[m], idcg10)
            loss = loss / 4.0

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if update_centroids:
                torch.nn.utils.clip_grad_norm_([centroids], 2.0)
            opt.step()
            # Keep Stiefel frames orthogonal if enabled
            if hasattr(model.head, "retract_all_stiefel") and any(f.use_qr for f in model.head.stiefel_modules()):
                model.head.retract_all_stiefel()
            sched.step()
            ep_loss += float(loss.item())
            n_batches += 1

        # Validation evaluation on [6000, 7000) vs [0, 7000)
        model.eval()
        q_val, _ = encode_trips(model, store, device=device, indices=np.arange(TRAIN, VAL),
                                    return_unweighted_psi=True, batch_size=96)
        b_now = centroids.detach().cpu().numpy().copy()
        vres = eval_with_fixed_codes(q_val, codes_all, b_now, gates_np, val_truth, TRAIN, VAL)
        history.append({"epoch": ep, "loss": round(ep_loss / n_batches, 4),
                        "val_r10": round(vres["macro_r10"], 3), "val_c250": round(vres["macro_c250"], 3)})
        print(f"    ep {ep}/{epochs} loss={ep_loss/n_batches:.4f} val_R10={vres['macro_r10']:.2f}% val_C250={vres['macro_c250']:.2f}% ({time.time()-t0:.0f}s)", flush=True)
        if vres["macro_r10"] > best_val_r10:
            best_val_r10 = vres["macro_r10"]
            best_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_books = b_now.copy()

    # Load best validation checkpoint & evaluate ONCE on test [7000, 10000) vs all 10,000
    model.load_state_dict(best_model_sd, strict=True)
    model.eval()
    q_test, _ = encode_trips(model, store, device=device, indices=np.arange(VAL, N),
                                 return_unweighted_psi=True, batch_size=96)
    verify_lut_vs_hard_decode(q_test, codes_all, best_books, gates_np, VAL)
    tres = eval_with_fixed_codes(q_test, codes_all, best_books, gates_np, test_truth, VAL, N)
    return {
        "best_val_r10": round(best_val_r10, 3),
        "history": history,
        "test": tres,
        "wall_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--s1", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["structured", "dense", "mlp_masked"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr-q", type=float, default=2e-5)
    ap.add_argument("--lr-c", type=float, default=5e-4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus, norm, store, _ = prepare_or_load_dataset_cache(args.dataset, Path("data"), TRAIN)
    s1_ck = torch.load(args.s1, map_location="cpu", weights_only=False)

    # Load exact train top-10, val top-10, test top-10 for all 4 measures
    train_top10 = {}
    val_truth = {}
    test_truth = {}
    for m in METRIC_NAMES:
        gt = load_gt_distance_matrix(args.dataset, m, Path("data"))
        t10 = np.empty((TRAIN, 10), dtype=np.int64)
        for i in range(TRAIN):
            row = gt[i, :TRAIN].copy()
            row[i] = np.inf
            top = np.argpartition(row, 10)[:10]
            t10[i] = top[np.argsort(row[top])]
        train_top10[m] = t10
        val_truth[m] = eq.true_neighbors(gt, TRAIN, VAL)
        test_truth[m] = eq.true_neighbors(gt, VAL, N)
        del gt

    results = {"dataset": args.dataset, "seed": args.seed, "epochs": args.epochs, "arms": {}}
    for arm in args.arms:
        # Handle both `structured/pq16.pt` and `structured_s2021/pq16.pt` naming conventions
        ckpt_path = args.ckpt_root / arm / "pq16.pt"
        if not ckpt_path.is_file():
            ckpt_path = args.ckpt_root / f"{arm}_s{args.seed}" / "pq16.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing pq16.pt for arm {arm} under {args.ckpt_root}")
        print(f"\n=== JPQ FACTORIAL: {args.dataset} s{args.seed} arm={arm} ({ckpt_path}) ===", flush=True)
        model = setup_arm(s1_ck, norm, arm)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd, strict=True)
        model.to(device).eval()

        with torch.no_grad():
            gates_np = {m: model.gates.get_effective_channel_weights(m).detach().cpu().numpy().ravel() for m in METRIC_NAMES}
            psi_all, _ = encode_trips(model, store, device=device, indices=np.arange(N),
                                          return_unweighted_psi=True, batch_size=96)
        codes_all, books_init = fit_frozen_pq(psi_all, seed=2021)
        base_test = eval_with_fixed_codes(psi_all[VAL:N], codes_all, books_init, gates_np, test_truth, VAL, N)
        verify_lut_vs_hard_decode(psi_all[VAL:N], codes_all, books_init, gates_np, VAL)
        print(f"  [1] posthoc_pq      : test R10={base_test['macro_r10']:.2f}% C250={base_test['macro_c250']:.2f}%", flush=True)

        print("  [2] query_only_cont (fixed C0, 6 epochs):", flush=True)
        q_only = run_continuation(model, store, codes_all, books_init, gates_np, train_top10,
                                  val_truth, test_truth, device, update_centroids=False,
                                  epochs=args.epochs, lr_q=args.lr_q, lr_c=0.0, seed=2021)
        print(f"      -> test R10={q_only['test']['macro_r10']:.2f}% C250={q_only['test']['macro_c250']:.2f}%", flush=True)

        print("  [3] jpq_joint (query + centroids C, 6 epochs):", flush=True)
        jpq = run_continuation(model, store, codes_all, books_init, gates_np, train_top10,
                               val_truth, test_truth, device, update_centroids=True,
                               epochs=args.epochs, lr_q=args.lr_q, lr_c=args.lr_c, seed=2021)
        print(f"      -> test R10={jpq['test']['macro_r10']:.2f}% C250={jpq['test']['macro_c250']:.2f}%", flush=True)

        results["arms"][arm] = {
            "ckpt": str(ckpt_path),
            "posthoc_pq": base_test,
            "query_only_cont": q_only,
            "jpq_joint": jpq,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nJPQ FACTORIAL COMPLETE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
