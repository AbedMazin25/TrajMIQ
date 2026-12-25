#!/usr/bin/env python3
"""Matched, warm, batch-one CPU requests on Porto-1M, one measure per invocation.

From the repository root: python -m trajmiq.experiments.matched_requests --metric dtw --out results/matched_dtw.json
For a smoke run add --queries 3 --repeats 1 (still builds all six full indexes).
Only the new JSON is written. Existing Stage-2 models, DB vectors and exact GT are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

# Must precede imports of numerical libraries, including transitive ones.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import faiss
import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()
from trajmiq.benchmark import _compute_recall_metrics
from trajmiq.experiments import e2e as e2e
from trajmiq.experiments.refine_1m import (
    C, HASH, K, M, N, NLIST, NPROBE, Q, SEED, TRAIN, SharedScan, build_indexes, load_gt,
)
from trajmiq.core.constants import L_MAX_DEFAULT, METRIC_NAMES, METRIC_NAME_TO_ID
from trajmiq.core.head import TrajMIQModel
from trajmiq.core.preprocess import IsotropicNormalizer, load_raw_dataset

DATASET = "porto_1m"
ROOT = PROJECT / "model" / "checkpoints"
WARM_IDS = range(N - Q - e2e.WARMUP, N - Q)


def single_thread_cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(1)
    nb.set_num_threads(1)
    threads = dict(torch=torch.get_num_threads(), torch_interop=torch.get_num_interop_threads(),
                   faiss=faiss.omp_get_max_threads(), numba=nb.get_num_threads())
    if torch.cuda.is_available() or set(threads.values()) != {1} or nb.config.DISABLE_JIT:
        raise RuntimeError(f"Expected CPU only, one thread and enabled Numba JIT: {threads}")
    return threads


def load_corpus(metric, queries):
    data = PROJECT / "data" / DATASET
    packed = data / "packed_trajs.npz"
    gt_path = data / f"gt_exact_q{N-Q}_Q{Q}_N{N}_tr{TRAIN}_{HASH}_{metric}.npy"
    for path in (packed, gt_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing; will not generate it: {path}")
    # load_gt checks alignment and resolves the full boundary tie by ID. Smoke
    # runs take the matching suffix of the same 200-row cache, never a new GT.
    gt = load_gt(gt_path)[-queries:]
    corpus = load_raw_dataset(data)
    if (len(corpus) != N or corpus.offsets[0] != 0 or np.any(np.diff(corpus.offsets) <= 0)
            or corpus.offsets[-1] != len(corpus.flat_xyt)):
        raise ValueError("Invalid Porto-1M packed corpus")
    norm = IsotropicNormalizer.fit_on_train(corpus, (0, TRAIN))
    if not norm.preproc_hash.startswith(HASH):
        raise ValueError(f"Raw corpus/GT hash mismatch: {norm.preproc_hash} vs {HASH}")
    xy, offsets = corpus.slice_xy_packed()
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite raw coordinates")
    raw = (METRIC_NAME_TO_ID[metric], *norm.erp_gap, xy, offsets)
    return corpus, norm, raw, gt, str(gt_path)


def load_model(name, norm):
    # trajmiq/stage2.py saves stage2_{metric}_best.pt and stage2_shared_best.pt.
    folder = ROOT / f"trajmiq_porto1m_s2021_{name}"
    path = folder / f"stage2_{name}_best.pt"
    vectors_path = folder / ("psi_shared.npy" if name == "shared" else f"embeddings_{name}.npy")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["metric"] != name or ckpt["seed"] != SEED:
        raise ValueError(f"Wrong metric or seed in {path}")
    saved = IsotropicNormalizer.from_dict(ckpt["normalizer"])
    if saved.train_range != norm.train_range or saved.preproc_hash != norm.preproc_hash:
        raise ValueError(f"Wrong training split or preprocessing hash in {path}")
    for key, value in norm.to_dict().items():
        if isinstance(value, float) and not np.isclose(value, getattr(saved, key), rtol=1e-8, atol=1e-10):
            raise ValueError(f"Wrong normalizer field {key} in {path}")

    # Original CPU recipe, including fields absent from the older metadata.
    recipe = dict(d_model=256, d_set=128, n_layers=4, n_heads=4, d_ff=768, embed_dim=128,
                  coord_only=True, v3_mode=False, use_stiefel_qr=True, use_gauss_lobatto=True,
                  zero_dyadic_blocks=False, zero_mass_blocks=False, posthoc_dense_ablation=False,
                  disable_measure_gates=False, sphere_l2_ablation=False)
    for key, value in recipe.items():
        if key in ckpt and ckpt[key] != value:
            raise ValueError(f"Incompatible {key}={ckpt[key]} in {path}")
    model = TrajMIQModel(**recipe, r_clip=norm.r_clip, l0_scale=norm.l0_scale,
                       l_arc0_scale=norm.l_arc0_scale, t0_scale=norm.t0_scale,
                       v0_scale=norm.v0_scale, erp_gap_iso=tuple(map(float, norm.erp_gap_iso)))
    state = ckpt["model_state_dict"]
    expected = model.state_dict()
    if len(state) != 191 or state.keys() != expected.keys():
        raise ValueError(f"{path}: expected 191 keys, got {len(state)}; "
                         f"missing={expected.keys() - state.keys()}, unexpected={state.keys() - expected.keys()}")
    for key, value in state.items():
        if value.dtype != expected[key].dtype or not torch.isfinite(value).all():
            raise ValueError(f"Invalid tensor {key} in {path}")
        if key.startswith("gates.mask_") and not torch.equal(value, expected[key]):
            raise ValueError(f"Incompatible gate mask {key} in {path}")
    model.load_state_dict(state, strict=True)
    model.eval()
    vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (N, 128) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError(f"Expected finite FP32 [{N},128] vectors in {vectors_path}")
    info = dict(checkpoint=str(path), vectors=str(vectors_path), seed=ckpt["seed"], epoch=ckpt.get("epoch"),
                state_keys=len(state), recipe=recipe, metadata_from_recipe=sorted(recipe.keys() - ckpt.keys()))
    return model, vectors, info


def encode(model, batch, metric):
    if metric is None:
        return e2e.encode(model, batch)  # unweighted shared Psi
    return model.get_embedding(batch, metric=metric, use_bf16_backbone=False)[0].numpy()


def verify_vectors(corpus, norm, model, metric, vectors, q_start):
    # Same raw-to-dump checks as e2e, also for the gated specialist.
    # Allow FP32 vs BF16 backbone drift, not drift in the raw coordinate blocks.
    ids = np.unique(np.r_[np.linspace(0, N - 1, 16, dtype=np.int64), q_start])
    actual = np.stack([encode(model, e2e.preprocess(corpus.get_traj(i), norm, model), metric) for i in ids])
    saved = vectors[ids]
    delta = actual - saved
    row = np.linalg.norm(delta, axis=1) / np.maximum(np.linalg.norm(saved, axis=1), 1e-8)

    def block_norm(x):
        return np.linalg.norm(x.reshape(len(ids), M, 8), axis=(0, 2))

    block = block_norm(delta) / np.maximum(block_norm(saved), 1e-8)
    report = dict(ids=ids.tolist(), mean_relative_l2=float(row.mean()), max_relative_l2=float(row.max()),
                  block_relative_l2=block.tolist(), max_abs=float(np.max(np.abs(delta))))
    if not (row.mean() <= .02 and row.max() <= .05 and block.max() <= .05
            and np.allclose(actual[:, :16], saved[:, :16], atol=5e-5, rtol=2e-4)):
        raise ValueError(f"CPU encoder ({metric or 'shared'}) disagrees with saved vectors: {report}")
    return report


def build_all(metric, shared, psi, vectors, raw_bytes):
    weights = {m: shared.gates.get_effective_channel_weights(m).numpy().reshape(-1) for m in METRIC_NAMES}
    if any(not np.isfinite(w).all() or not w.any() for w in weights.values()):
        raise ValueError("Invalid shared metric gate weights")
    rms = np.sqrt(np.mean(np.stack(list(weights.values())).astype(np.float64) ** 2, axis=0)).astype(np.float32)
    indexes, builds = build_indexes(vectors, raw_bytes)  # specialist PQ, OPQ and IVF-PQ
    for name, scale in (("Shared", np.ones_like(rms)), ("Shared_RMS", rms)):
        index = SharedScan(weights[metric], psi, scale)
        # Keep only code/centroid scoring state. Never use shortlist(), which
        # would substitute a saved database row for the new request's vector.
        del index.vectors
        indexes[name] = index
        builds[name] = dict(train_sec=index.trained_sec, add_sec=index.add_sec,
                            code_sha256=hashlib.sha256(index.codes).hexdigest())

    # benchmark settings, but a single single-threaded build in row order,
    # held fixed across warmup, both output depths and all repeats.
    print("Building frozen HNSW32 on one CPU thread", flush=True)
    hnsw = faiss.IndexHNSWFlat(vectors.shape[1], 32)
    hnsw.hnsw.efConstruction = 128
    hnsw.hnsw.efSearch = 256
    start = perf_counter_ns()
    hnsw.add(vectors)
    if hnsw.ntotal != N:
        raise RuntimeError(f"Incomplete HNSW: {hnsw.ntotal}")
    indexes["HNSW32_ef256"] = hnsw
    builds["HNSW32_ef256"] = dict(add_sec=(perf_counter_ns() - start) / 1e9, efConstruction=128,
                                    efSearch=256, threads=1, insertion="one add in corpus order; frozen")
    return indexes, builds


def request(qid, index, refine, model, gate_metric, corpus, norm, raw):
    """One independent request, from resident original points to ten IDs."""
    t0 = perf_counter_ns()
    trip = corpus.get_traj(qid)
    if refine:
        query_xy = np.ascontiguousarray(trip[:, :2], dtype=np.float64)
    batch = e2e.preprocess(trip, norm, model)
    t1 = perf_counter_ns()
    z = encode(model, batch, gate_metric)
    t2 = perf_counter_ns()
    count = C if refine else K
    if isinstance(index, SharedScan):
        diff = z.reshape(M, 1, 8) - index.centers
        lut = np.sum(index.w2 * (diff * diff), axis=-1)[None, :, :]
        t3 = perf_counter_ns()
        ids = index.lookup(index.codes, lut, np.array([qid], dtype=np.int64), count)[0]
    else:
        # FAISS fuses scoring and selection, including the OPQ transform.
        t3 = t2
        ids = index.search(z[None, :], count + 1)[1][0]
    ids = ids[(ids >= 0) & (ids < N) & (ids != qid)][:count]
    if len(ids) != count or np.unique(ids).size != count:
        raise RuntimeError(f"Expected {count} distinct non-self IDs for query {qid}")
    t4 = perf_counter_ns()
    if refine:
        distances = e2e.exact_distances(query_xy, ids, qid, *raw)
        top = ids[np.lexsort((ids, distances))[:K]]
        t5 = perf_counter_ns()
    else:
        top, t5 = ids, t4
    stages = dict(raw_compact_collate=t1-t0, encode=t2-t1, scan_select=t4-t3, whole=t5-t0)
    if gate_metric is None:
        stages["lut"] = t3-t2
    if refine:
        stages["rerank_output"] = t5-t4
    return stages, top, ids if refine else None


def summarize(rows, truth):
    stages, top, candidates = zip(*rows)
    per_request, latency = {}, {}
    for stage in stages[0]:
        ms = np.array([s[stage] for s in stages], dtype=np.float64) / 1e6
        per_request[stage] = ms.tolist()
        p50, p95, p99 = np.percentile(ms, [50, 95, 99]).tolist()
        latency[stage] = dict(mean=float(ms.mean()), p50=p50, p95=p95, p99=p99)
    top = np.stack(top)
    recall = _compute_recall_metrics(top, truth)  # only the @1 and @10 fields apply
    hits = [len(set(pred).intersection(gt)) / K for pred, gt in zip(top, truth)]
    result = {"requests": len(rows), "latency_ms": latency, "per_request_ms": per_request,
              "HR@1": recall["HR@1"], "HR@10": recall["HR@10"], "per_request_HR@10": hits,
              "top10_ids": top.tolist()}
    if candidates[0] is not None:
        result["candidate_ids"] = np.stack(candidates).tolist()
        result["R10@250"] = float(np.mean([len(set(ids).intersection(gt)) / K
                                           for ids, gt in zip(candidates, truth)]))
    return result


def benchmark(metric, query_ids, repeats, indexes, shared, specialist, corpus, norm, raw, gt):
    arms = {}
    for name, index in indexes.items():
        encoder = (shared, None) if isinstance(index, SharedScan) else (specialist, metric)
        for refine in (False, True):
            label = name + ("_refine_C250" if refine else "_search")
            arms[label] = (index, refine, *encoder, corpus, norm, raw)
    for qid in WARM_IDS:
        for args in arms.values():
            request(qid, *args)
    rng = np.random.default_rng(SEED)
    order = []
    rows = {label: [] for label in arms}
    labels = list(arms)
    for repeat in range(1, repeats + 1):
        for qid in rng.permutation(query_ids).tolist():
            rng.shuffle(labels)
            order.append(dict(repeat=repeat, query_id=qid, arms=labels.copy()))
            for label in labels:
                rows[label].append(request(qid, *arms[label]))
    # Align cached truth only after timing. Method arrays follow the paired
    # execution order, not sorted query ID order; repeats are not new queries.
    truth = gt[[block["query_id"] - query_ids[0] for block in order]]
    return order, {label: summarize(samples, truth) for label, samples in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=METRIC_NAMES, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file; never overwritten")
    parser.add_argument("--queries", type=int, default=Q, help="Last 1 to 200 IDs (default: 200)")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if os.path.lexists(args.out):
        parser.error(f"Refusing to overwrite {args.out}")
    if not 1 <= args.queries <= Q or args.repeats < 1:
        parser.error(f"Require 1 <= --queries <= {Q} and positive --repeats")
    threads = single_thread_cpu()
    metric = args.metric
    query_ids = list(range(N - args.queries, N))
    corpus, norm, raw, gt, gt_path = load_corpus(metric, args.queries)
    raw_bytes = raw[-2].nbytes + raw[-1].nbytes
    shared, psi, shared_info = load_model("shared", norm)
    specialist, vectors, dedicated_info = load_model(metric, norm)
    with torch.inference_mode():
        shared_info["verification"] = verify_vectors(corpus, norm, shared, None, psi, query_ids[0])
        dedicated_info["verification"] = verify_vectors(corpus, norm, specialist, metric, vectors, query_ids[0])
        print(f"Verified both encoders; building six {metric} indexes", flush=True)
        indexes, builds = build_all(metric, shared, psi, vectors, raw_bytes)
        del psi, vectors
        order, methods = benchmark(metric, query_ids, args.repeats, indexes, shared, specialist,
                                   corpus, norm, raw, gt)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(
        dataset=DATASET, metric=metric, n_db=N, train_range_half_open=[0, TRAIN],
        preproc_hash=norm.preproc_hash, max_len=L_MAX_DEFAULT, erp_gap=norm.erp_gap,
        device="cpu", threads=threads, batch_size=1, faiss_version=faiss.__version__,
        torch_version=str(torch.__version__), seed=SEED, queries=args.queries, repeats=args.repeats,
        query_ids=query_ids, warmup_ids=list(WARM_IDS), gt_cache=gt_path, gt_top10_ids=gt.tolist(),
        k=K, C=C, self_excluded=True, pq_bytes=M, nlist=NLIST, nprobe=NPROBE,
        shared=shared_info, specialist=dedicated_info, builds=builds, paired_order=order, methods=methods,
        timing="Warm, serial, independent raw-to-top10 requests. Shared and Shared_RMS use TrajMIQ "
               "weighted ADC (separate LUT stage); others use specialist FAISS search including any OPQ. "
               "scan_select includes non-self selection and validation. Refine additionally scores exactly "
               "250 original raw trajectories in float64 and orders by (distance, ID). Whole is directly "
               "timed. Excludes setup, warmup, GT, recall and serialization. No encoding amortization.",
        alignment="gt_top10_ids follows query_ids. Each method's arrays follow paired_order; statistics "
                  "pool timed requests across repeats of the same queries, not independent extra queries.",
        memory=dict(raw_csr_bytes=raw_bytes, process_peak_rss_bytes=int(peak) * (1 if sys.platform == "darwin" else 1024),
                    caveat="Process high-water mark before JSON serialization, including setup/build, GT reads, "
                           "both models and all six indexes. Not per-index serving memory. Any build payload "
                           "estimates exclude models, workspaces and allocator overhead."),
    )
    payload = json.dumps(report, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(f"Saved {len(order)} paired blocks of {len(methods)} requests to {args.out}")


if __name__ == "__main__":
    main()
