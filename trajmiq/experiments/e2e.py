#!/usr/bin/env python3
"""Time serial TrajMIQ-Shared requests, from resident raw points to ranked IDs.

From the repository root: python -m trajmiq.experiments.e2e --dataset porto_1m --queries 200 --out run.json
Use --dataset porto --queries 5 for a short check. Each measure gets a fresh
batch-one encode of each query. Index construction, verification, warm-up,
ground-truth reads, scoring and JSON serialization are outside the timers.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"

import faiss
import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()
from trajmiq.benchmark import _compute_recall_metrics
from trajmiq.core.constants import L_MAX_DEFAULT, METRIC_NAME_TO_ID, METRIC_NAMES
from trajmiq.core.eval import _make_quiet_pq, _weighted_adc_topk_numba
from trajmiq.core.exact_bnb import metric2d_ieee
from trajmiq.core.head import TrajMIQModel
from trajmiq.core.preprocess import (
    CompactedTrajectoryStore, IsotropicNormalizer, TrajectoryBatchCollate, load_raw_dataset,
)
from trajmiq.training import load_gt_distance_matrix

# trajmiq/experiments/wave_trajmiq_v3p_fastfinish.sh and trajmiq/experiments/waves/wave_atlas_gpu2_1m.sh.
# The latter uses the original four-layer, block-gated model, NOT v3.
PROFILES = {
    "porto": ("trajmiq_v3p2_porto_s2021_shared", 10_000, 6_000, 6, True),
    "porto_1m": ("trajmiq_porto1m_s2021_shared", 1_000_000, 50_000, 4, False),
}
C, K, WARMUP = 250, 50, 5
STAGES = ("normalize_compact_collate", "encode", "lut", "scan_select", "rerank_output", "whole")


def load_shared(path, norm, layers, v3, allow_missing_aux):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["metric"] != "shared" or ckpt["seed"] != 2021:
        raise ValueError(f"Expected seed-2021 Stage-2 shared checkpoint: {path}")
    saved_norm = IsotropicNormalizer.from_dict(ckpt["normalizer"])
    if saved_norm.train_range != norm.train_range or saved_norm.preproc_hash != norm.preproc_hash:
        raise ValueError("Checkpoint and raw training split have different normalizers")
    for name, value in norm.to_dict().items():
        if isinstance(value, float) and not np.isclose(value, getattr(saved_norm, name), rtol=1e-8, atol=1e-10):
            raise ValueError(f"Checkpoint normalizer mismatch: {name}")

    # Old archives may predate the v3_mode metadata. Require the exact run
    # recipe, strict tensor shapes/keys and independent raw-to-Psi agreement.
    recipe = dict(d_model=256, d_set=128, n_layers=layers, n_heads=4, d_ff=768,
                  embed_dim=128, coord_only=True, v3_mode=v3, use_stiefel_qr=True,
                  use_gauss_lobatto=True, zero_dyadic_blocks=False, zero_mass_blocks=False,
                  posthoc_dense_ablation=False, disable_measure_gates=False, sphere_l2_ablation=False)
    for key, expected in recipe.items():
        if key in ckpt and ckpt[key] != expected:
            raise ValueError(f"Incompatible {key}: got {ckpt[key]}, expected {expected}")
    model = TrajMIQModel(**recipe, r_clip=norm.r_clip, l0_scale=norm.l0_scale,
                       l_arc0_scale=norm.l_arc0_scale, t0_scale=norm.t0_scale,
                       v0_scale=norm.v0_scale, erp_gap_iso=tuple(map(float, norm.erp_gap_iso)))
    state = ckpt["model_state_dict"]
    omitted = []
    if allow_missing_aux:
        # TrajMIQModel.forward never references these Stage-1-only heads. Remove
        # only wholly absent modules; never initialize missing retrieval weights.
        for name in ("jepa_cross_predictor", "set_jepa_predictor", "jepa_predictor", "scale_head"):
            if not any(k.startswith(name + ".") for k in state):
                delattr(model, name)
                omitted.append(name)
    # strict=True checks names and shapes but would silently cast dtypes.
    for name, expected in model.state_dict().items():
        if name not in state:
            continue  # load_state_dict reports all missing keys together
        value = state[name]
        if value.dtype != expected.dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid dtype or non-finite tensor: {name}")
        if name.startswith("gates.mask_") and not torch.equal(value, expected):
            raise ValueError(f"Wrong structural mask: {name}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, {"recipe": recipe, "metadata_from_recipe": sorted(recipe.keys() - ckpt.keys()),
                   "omitted_stage1_modules": omitted, "epoch": ckpt.get("epoch"), "seed": ckpt["seed"]}


def preprocess(raw, norm, model):
    store = CompactedTrajectoryStore.build_from_trajs(
        [raw], norm, max_len=L_MAX_DEFAULT, coord_only=model.coord_only
    )
    return TrajectoryBatchCollate(store)([0])


def encode(model, batch):
    # No post-hoc projection or sphere ablation in either recipe: metric=None
    # concatenates the same unweighted blocks as encode_trips(..., return_unweighted_psi=True).
    return model.get_embedding(batch, metric=None, use_bf16_backbone=False)[0].numpy()


def verify_psi(corpus, norm, model, psi, q_start):
    ids = np.unique(np.r_[np.linspace(0, len(corpus) - 1, 16, dtype=np.int64), q_start])
    actual = np.stack([encode(model, preprocess(corpus.get_traj(i), norm, model)) for i in ids])
    saved = psi[ids]
    # GPU dumps use a BF16 backbone on supported devices; CPU inference uses
    # FP32. Check each row AND each pooled block so large blocks cannot hide
    # a bad small one. The raw-coordinate blocks bypass the backbone entirely.
    delta = actual - saved
    row_err = np.linalg.norm(delta, axis=1) / np.maximum(np.linalg.norm(saved, axis=1), 1e-8)

    def block_norm(x):
        return np.linalg.norm(x.reshape(len(ids), 16, 8), axis=(0, 2))

    block_err = block_norm(delta) / np.maximum(block_norm(saved), 1e-8)
    report = {"ids": ids.tolist(), "mean_relative_l2": float(row_err.mean()),
              "max_relative_l2": float(row_err.max()), "block_relative_l2": block_err.tolist(),
              "max_abs": float(np.max(np.abs(delta)))}
    if not (row_err.mean() <= 0.02 and row_err.max() <= 0.05 and block_err.max() <= 0.05
            and np.allclose(actual[:, :16], saved[:, :16], atol=5e-5, rtol=2e-4)):
        raise ValueError(f"Raw CPU embeddings disagree with psi_shared.npy: {report}")
    return report


def build_index(psi, train_end):
    pq = _make_quiet_pq(faiss, psi.shape[1], 16, 8)
    if not np.isfinite(psi[:train_end]).all():
        raise ValueError("Non-finite PQ training data")
    pq.train(np.ascontiguousarray(psi[:train_end]))
    codes = np.empty((len(psi), 16), dtype=np.uint8)
    for lo in range(0, len(psi), 32768):
        chunk = np.ascontiguousarray(psi[lo:lo + 32768])
        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite database embeddings near row {lo}")
        codes[lo:lo + len(chunk)] = pq.sa_encode(chunk)
    return codes, faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, 8)


@nb.njit(fastmath=False)
def exact_distances(query_xy, candidates, qid, metric_id, gx, gy, flat_xy, offsets):
    # Use the request's uncompressed observations, not a prepacked DB copy
    # of the query or a row of cached ground truth.
    distances = np.empty(len(candidates), dtype=np.float64)
    for i, cid in enumerate(candidates):
        if cid < 0 or cid == qid or cid >= len(offsets) - 1:
            raise ValueError("Invalid or self candidate")
        target = flat_xy[offsets[cid]:offsets[cid + 1]]
        distances[i] = metric2d_ieee(query_xy, target, metric_id, gx, gy)
        if not np.isfinite(distances[i]):
            raise ValueError("Non-finite reranking distance")
    return distances


def measure(metric, query_ids, corpus, norm, model, codes, centroids, flat_xy, offsets):
    metric_id = METRIC_NAME_TO_ID[metric]
    gx, gy = norm.erp_gap
    w2 = model.gates.get_effective_channel_weights(metric).numpy()[:, None, :] ** 2
    if not np.isfinite(w2).all() or not w2.any():
        raise ValueError(f"Invalid shared gate weights for {metric}")

    def request(qid):
        t0 = perf_counter_ns()
        raw = corpus.get_traj(qid)
        query_xy = np.ascontiguousarray(raw[:, :2], dtype=np.float64)
        batch = preprocess(raw, norm, model)
        t1 = perf_counter_ns()
        z = encode(model, batch)
        t2 = perf_counter_ns()
        diff = z.reshape(16, 1, 8) - centroids
        lut = np.sum(w2 * (diff * diff), axis=-1)[None, :, :]
        t3 = perf_counter_ns()
        # Fused scan and ordered top-C selection skips qid before admission.
        candidates = _weighted_adc_topk_numba(codes, lut, np.array([qid], dtype=np.int64), C)[0]
        t4 = perf_counter_ns()
        distances = exact_distances(query_xy, candidates, qid, metric_id, gx, gy, flat_xy, offsets)
        ranked = candidates[np.lexsort((candidates, distances))[:K]]
        t5 = perf_counter_ns()
        return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0), candidates[:K], ranked

    for qid in range(query_ids[0] - WARMUP, query_ids[0]):
        request(qid)
    start = perf_counter_ns()
    rows = [request(qid) for qid in query_ids]
    elapsed = (perf_counter_ns() - start) / 1e9
    times, adc, ranked = zip(*rows)
    return np.asarray(times) / 1e6, elapsed, np.stack(adc), np.stack(ranked)


def cached_truth(dataset, metric, query_ids, norm):
    """Read only existing GT; for 1M map the matching tail cache one row at a time."""
    n, q = query_ids.stop, len(query_ids)
    if dataset == "porto":
        try:
            matrix = load_gt_distance_matrix(dataset, metric, PROJECT / "data")
        except FileNotFoundError:
            return None, None
        if matrix.shape != (n, n):
            raise ValueError(f"Wrong {metric} Porto GT shape: {matrix.shape}")
        rows = matrix[-q:]
        source = "training.load_gt_distance_matrix"
    else:
        for size in sorted({q, 200}):
            if size < q:
                continue
            name = (f"gt_exact_q{n-size}_Q{size}_N{n}_tr{norm.train_range[1]}_"
                    f"{norm.preproc_hash[:8]}_{metric}.npy")
            path = PROJECT / "data" / dataset / name
            if path.is_file():
                matrix = np.load(path, mmap_mode="r", allow_pickle=False)
                if matrix.shape != (size, n):
                    raise ValueError(f"Wrong GT shape for {path}: {matrix.shape}")
                rows, source = matrix[-q:], name
                break
        else:
            return None, None
    top = np.empty((q, K), dtype=np.int64)
    for i, qid in enumerate(query_ids):
        row = rows[i].copy()
        row[qid] = np.inf
        cutoff = np.partition(row, K - 1)[K - 1]
        if not np.isfinite(cutoff):
            raise ValueError(f"Insufficient finite GT for query {qid}")
        ids = np.flatnonzero(row <= cutoff)
        top[i] = ids[np.lexsort((ids, row[ids]))[:K]]
    return top, source


def summarize(times, elapsed):
    latency = {}
    for name, values in zip(STAGES, times.T):
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        latency[name] = dict(mean=float(values.mean()), p50=float(p50), p95=float(p95), p99=float(p99))
    return {"requests": len(times), "latency_ms": latency, "serial_wall_s": elapsed,
            "serial_qps": len(times) / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PROFILES, required=True)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-missing-aux", action="store_true",
                        help="Permit wholly absent, inference-unused Stage-1 predictor modules only")
    args = parser.parse_args()
    if os.path.lexists(args.out):
        parser.error(f"Refusing to overwrite {args.out}")
    run, n, train_end, layers, v3 = PROFILES[args.dataset]
    if not 1 <= args.queries <= n - train_end - 1000:
        parser.error("--queries must be positive and stay outside training and validation")
    query_ids = range(n - args.queries, n)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    nb.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    threads = dict(torch=torch.get_num_threads(), torch_interop=torch.get_num_interop_threads(),
                   numba=nb.get_num_threads(), faiss=faiss.omp_get_max_threads())
    if set(threads.values()) != {1} or nb.config.DISABLE_JIT:
        raise RuntimeError(f"Requires single-thread CPU execution and enabled Numba JIT: {threads}")

    folder = PROJECT / "model" / "checkpoints" / run
    psi = np.load(folder / "psi_shared.npy", mmap_mode="r", allow_pickle=False)
    corpus = load_raw_dataset(PROJECT / "data", args.dataset)
    if len(corpus) != n or psi.shape != (n, 128) or psi.dtype != np.float32:
        raise ValueError(f"Expected {n} raw trips and FP32 Psi[{n},128], got {len(corpus)}, {psi.shape}, {psi.dtype}")
    norm = IsotropicNormalizer.fit_on_train(corpus, (0, train_end))
    model, metadata = load_shared(folder / "stage2_shared_best.pt", norm, layers, v3, args.allow_missing_aux)
    result = dict(method="TrajMIQ-Shared PQ16 weighted ADC + exact C250", dataset=args.dataset,
                  run=run, checkpoint=metadata, preproc_hash=norm.preproc_hash, max_len=L_MAX_DEFAULT,
                  device="cpu", threads=threads, batch_size=1, n_db=n, pq_train_end=train_end,
                  query_range=[query_ids.start, n], queries_per_metric=len(query_ids),
                  warmup_per_metric=WARMUP, candidates=C, k_out=K, self_excluded=True, metrics={})
    with torch.inference_mode():
        result["psi_check"] = verify_psi(corpus, norm, model, psi, query_ids.start)
        codes, centroids = build_index(psi, train_end)
        del psi
        flat_xy, offsets = corpus.slice_xy_packed()
        samples, wall = [], 0.0
        for metric in METRIC_NAMES:
            times, seconds, adc, ranked = measure(
                metric, query_ids, corpus, norm, model, codes, centroids, flat_xy, offsets
            )
            samples.append(times)
            wall += seconds
            gt, source = cached_truth(args.dataset, metric, query_ids, norm)
            result["metrics"][metric] = {
                **summarize(times, seconds), "gt_cache": source,
                "adc_recall": _compute_recall_metrics(adc, gt) if gt is not None else None,
                "reranked_recall": _compute_recall_metrics(ranked, gt) if gt is not None else None,
                "per_query_ms": dict(zip(STAGES, times.T.tolist())), "top50_ids": ranked.tolist(),
            }
        result["all_requests"] = summarize(np.concatenate(samples), wall)
    payload = json.dumps(result, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(f"Saved {len(query_ids)} requests per metric to {args.out}")


if __name__ == "__main__":
    main()
