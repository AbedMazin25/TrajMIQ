#!/usr/bin/env python3
"""
V6 Experiment 2 (Zero-Training PQ16 & Shared Weighted-ADC Robustness on Porto-10K):
Evaluates already-trained full-tier checkpoints (`trajmiq_v3_porto_s2021_{hausdorff,dtw,frechet,erp,shared}`)
under subsampling (75%, 50%, 25% kept) and GPS Gaussian jitter (10m, 30m, 50m)
after 16-byte PQ16 (single-metric) and 4 B/metric Shared Weighted-ADC compression,
evaluated against original unperturbed ground-truth neighborhoods (clean GT).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
import torch

PROJECT_DIR = Path.cwd()

from trajmiq.core.preprocess import CompactedTrajectoryStore
from trajmiq.core.eval import encode_trips, evaluate_protocol
from trajmiq.core.head import METRIC_NAMES, TrajMIQModel
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache


def _load_model(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = TrajMIQModel(
        embed_dim=int(ck.get("embed_dim", 128)),
        d_model=int(ck.get("d_model", 256)),
        d_set=int(ck.get("d_set", 128)),
        n_layers=int(ck.get("n_layers", 6)),
        n_heads=int(ck.get("n_heads", 4)),
        d_ff=int(ck.get("d_ff", 768)),
        coord_only=bool(ck.get("coord_only", True)),
        v3_mode=bool(ck.get("v3_mode", True)),
        use_stiefel_qr=bool(ck.get("use_stiefel_qr", True)),
        use_gauss_lobatto=bool(ck.get("use_gauss_lobatto", True)),
    )
    m.load_state_dict(ck["model_state_dict"], strict=False)
    return m.to(device).eval(), ck


def _hr10_from_ids(nn_ids: np.ndarray, gt_top10: np.ndarray, test_q: np.ndarray) -> float:
    hits = 0
    for qi, qid in enumerate(test_q):
        cands = [int(x) for x in nn_ids[qi] if int(x) != int(qid)][:10]
        hits += len(set(cands).intersection(set(gt_top10[qi].tolist())))
    return float(hits / (10.0 * len(test_q)) * 100.0)


def _pq16_search(db_vecs: np.ndarray, q_vecs: np.ndarray, train_end: int) -> np.ndarray:
    d = db_vecs.shape[1]
    pq = faiss.IndexPQ(d, 16, 8)
    pq.pq.cp.niter = 25
    pq.pq.cp.verbose = False
    pq.train(np.ascontiguousarray(db_vecs[:train_end], dtype=np.float32))
    pq.add(np.ascontiguousarray(db_vecs, dtype=np.float32))
    _, ids = pq.search(np.ascontiguousarray(q_vecs, dtype=np.float32), 12)
    return ids


def _wadc_search(
    psi_db: np.ndarray,
    psi_q: np.ndarray,
    w_ch: np.ndarray,
    train_end: int,
) -> np.ndarray:
    d = psi_db.shape[1]
    pq = faiss.IndexPQ(d, 16, 8)
    pq.pq.cp.niter = 25
    pq.pq.cp.verbose = False
    pq.train(np.ascontiguousarray(psi_db[:train_end], dtype=np.float32))
    codes = np.ascontiguousarray(pq.sa_encode(np.ascontiguousarray(psi_db, dtype=np.float32)), dtype=np.uint8)
    centroids = faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, 8)
    w2 = w_ch.reshape(16, 1, 8) ** 2
    n_q = psi_q.shape[0]
    n_db = psi_db.shape[0]
    out_ids = np.empty((n_q, 12), dtype=np.int64)
    # Chunked LUT scan
    for qi in range(n_q):
        q_blk = psi_q[qi].reshape(16, 1, 8)
        lut = np.sum(w2 * (q_blk - centroids) ** 2, axis=2)  # (16, 256)
        dists = np.zeros(n_db, dtype=np.float32)
        for b in range(16):
            dists += lut[b, codes[:, b]]
        top = np.argpartition(dists, 12)[:12]
        top = top[np.argsort(dists[top])]
        out_ids[qi] = top
    return out_ids


def _build_perturbed_stores(corpus, normalizer, test_q: np.ndarray) -> Dict[str, CompactedTrajectoryStore]:
    rng = np.random.default_rng(2027)
    stores: Dict[str, CompactedTrajectoryStore] = {}
    for keep_rate in (0.75, 0.50, 0.25):
        pert: List[np.ndarray] = []
        for idx in test_q:
            t = corpus.get_traj(int(idx))
            L = len(t)
            if L <= 4:
                pert.append(t)
            else:
                n_keep = max(2, int(round(L * keep_rate)))
                chosen = np.sort(rng.choice(L, size=n_keep, replace=False))
                pert.append(t[chosen])
        stores[f"keep_{int(keep_rate*100)}pct"] = CompactedTrajectoryStore.build_from_trajs(
            pert, normalizer, max_len=256, coord_only=True
        )
    for meters in (10, 30, 50):
        deg_std = float(meters) / 111_111.0
        pert = []
        for idx in test_q:
            t = corpus.get_traj(int(idx)).copy()
            t[:, :2] += rng.normal(0.0, deg_std, size=(len(t), 2)).astype(t.dtype)
            pert.append(t)
        stores[f"jitter_{meters}m"] = CompactedTrajectoryStore.build_from_trajs(
            pert, normalizer, max_len=256, coord_only=True
        )
    return stores


def main() -> None:
    os.chdir(PROJECT_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_end, val_end = 6000, 7000
    data_root = Path("data")
    corpus, normalizer, store, _ = prepare_or_load_dataset_cache(
        dataset="porto", data_root=data_root, train_end=train_end, max_len=256, coord_only=True
    )
    n_total = corpus.n_trajs
    test_q = np.arange(val_end, n_total, dtype=np.int64)
    all_g = np.arange(0, n_total, dtype=np.int64)
    pert_stores = _build_perturbed_stores(corpus, normalizer, test_q)

    # Precompute clean GT top-10 per metric
    gt_top10_by_m: Dict[str, np.ndarray] = {}
    dist_by_m: Dict[str, np.ndarray] = {}
    for m in METRIC_NAMES:
        dm = load_gt_distance_matrix("porto", m, data_root=data_root)
        dist_by_m[m] = dm
        gt10 = np.empty((len(test_q), 10), dtype=np.int64)
        for qi, qid in enumerate(test_q):
            row = dm[qid].copy()
            row[qid] = np.inf
            gt10[qi] = np.argsort(row)[:10]
        gt_top10_by_m[m] = gt10

    results: Dict[str, Any] = {"single_metric_pq16": {}, "shared_wadc_4bm": {}}

    # 1. Single-metric 16B PQ16 robustness
    for m in METRIC_NAMES:
        ckpt_p = Path(f"model/checkpoints/trajmiq_v3_porto_s2021_{m}/stage2_{m}_best.pt")
        model, _ = _load_model(ckpt_p, device)
        z_db, _ = encode_trips(model, store, device=device, metric=m, batch_size=256)
        clean_ids = _pq16_search(z_db, z_db[test_q], train_end)
        row_out = {"clean_pq16": _hr10_from_ids(clean_ids, gt_top10_by_m[m], test_q)}
        for pname, pstore in pert_stores.items():
            z_q, _ = encode_trips(model, pstore, device=device, metric=m, batch_size=256)
            p_ids = _pq16_search(z_db, z_q, train_end)
            row_out[pname] = _hr10_from_ids(p_ids, gt_top10_by_m[m], test_q)
        results["single_metric_pq16"][m] = row_out
        print(f"[PQ16-ROBUST {m:9s}] {row_out}", flush=True)

    # 2. Shared 4 B/m Weighted-ADC robustness
    sh_p = Path("model/checkpoints/trajmiq_v3_porto_s2021_shared/stage2_shared_best.pt")
    sh_model, _ = _load_model(sh_p, device)
    psi_db, _ = encode_trips(sh_model, store, device=device, metric=None, batch_size=256)
    psi_pert = {
        pname: encode_trips(sh_model, pstore, device=device, metric=None, batch_size=256)[0]
        for pname, pstore in pert_stores.items()
    }
    for m in METRIC_NAMES:
        w_ch = sh_model.gates.get_effective_channel_weights(m).detach().cpu().numpy().reshape(-1).astype(np.float32)
        clean_ids = _wadc_search(psi_db, psi_db[test_q], w_ch, train_end)
        row_out = {"clean_4bm": _hr10_from_ids(clean_ids, gt_top10_by_m[m], test_q)}
        for pname, pq_vecs in psi_pert.items():
            p_ids = _wadc_search(psi_db, pq_vecs, w_ch, train_end)
            row_out[pname] = _hr10_from_ids(p_ids, gt_top10_by_m[m], test_q)
        results["shared_wadc_4bm"][m] = row_out
        print(f"[4BM-ROBUST  {m:9s}] {row_out}", flush=True)

    out_dir = Path("results/v6_pq16_robustness")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "porto_pq16_robustness.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
