#!/usr/bin/env python3
"""CPU-only Porto-1M retrieval from saved dedicated embeddings and exact GT.

From the repository root: python -m trajmiq.experiments.refine_1m --metric dtw --out results/refine_dtw.json
The 200 queries are held out of fitting, but indexed: exclude each query's own ID.
No model inference, compaction, GT generation or cache writes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Set before NumPy, FAISS, Numba and the trajmiq package's transitive torch import.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import faiss
import numba as nb
import numpy as np

PROJECT = Path.cwd()
from trajmiq.core.constants import METRIC_NAME_TO_ID
from trajmiq.core.eval import _make_quiet_opq, _make_quiet_pq
from trajmiq.core.exact_bnb import metric2d_ieee
from trajmiq.core.preprocess import IsotropicNormalizer, load_raw_dataset

N, TRAIN, Q = 1_000_000, 50_000, 200
K, C, M = 10, 250, 16
NLIST, NPROBE = 1000, 64
SEED, BOOT = 2021, 10_000
HASH = "e2175191"
QIDS = np.arange(N - Q, N, dtype=np.int64)


def load_gt(path):
    """Match benchmark's (distance, ID) ordering, one cached row at a time."""
    gt = np.load(path, mmap_mode="r", allow_pickle=False)
    if gt.shape != (Q, N) or gt.dtype.kind != "f":
        raise ValueError(f"Unexpected GT shape/dtype: {gt.shape}, {gt.dtype}")
    top = np.empty((Q, K), dtype=np.int64)
    for i, qid in enumerate(QIDS):
        row = np.asarray(gt[i], dtype=np.float64).copy()
        if not np.isfinite(row).all() or row.min() < 0 or row[qid] != 0:
            raise ValueError(f"Invalid or misaligned GT row for query {qid}")
        row[qid] = np.inf
        # Retain the entire boundary tie before selecting by ID.
        ids = np.flatnonzero(row <= np.partition(row, K - 1)[K - 1])
        top[i] = ids[np.lexsort((ids, row[ids]))[:K]]
    return top


def load_inputs(metric):
    data = PROJECT / "data" / "porto_1m"
    gt_path = data / f"gt_exact_q{N-Q}_Q{Q}_N{N}_tr{TRAIN}_{HASH}_{metric}.npy"
    ckpt = PROJECT / "model" / "checkpoints" / f"trajmiq_porto1m_s2021_{metric}"
    emb_path = ckpt / f"embeddings_{metric}.npy"
    for path in (gt_path, emb_path, data / "packed_trajs.npz"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input (will not generate it): {path}")
    vectors = np.load(emb_path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (N, 128) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError(f"Expected finite float32 ({N}, 128) embeddings: {emb_path}")
    gt = load_gt(gt_path)
    # Avoid prepare_or_load_dataset_cache: it can build compacted/model caches.
    corpus = load_raw_dataset(data)
    if len(corpus) != N or corpus.offsets[0] != 0 or np.any(np.diff(corpus.offsets) <= 0):
        raise ValueError("Expected one million nonempty raw Porto trajectories")
    if corpus.offsets[-1] != len(corpus.flat_xyt):
        raise ValueError("Invalid packed corpus offsets")
    norm = IsotropicNormalizer.fit_on_train(corpus, train_range=(0, TRAIN))
    if not norm.preproc_hash.startswith(HASH):
        raise ValueError(f"Corpus/GT preprocessing hash mismatch: {norm.preproc_hash} vs {HASH}")
    xy, offsets = corpus.slice_xy_packed()
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite raw coordinates")
    inputs = {"embeddings": str(emb_path), "gt_cache": str(gt_path),
              "raw_corpus": str(data / "packed_trajs.npz"), "preproc_hash": norm.preproc_hash,
              "erp_gap": norm.erp_gap}
    raw = (METRIC_NAME_TO_ID[metric], *norm.erp_gap, xy, offsets)
    return np.ascontiguousarray(vectors), gt, raw, inputs


def build_indexes(vectors, raw_bytes):
    d = vectors.shape[1]
    ivf = faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, NLIST, M, 8)
    ivf.nprobe = NPROBE
    ivf.cp.min_points_per_centroid = ivf.pq.cp.min_points_per_centroid = 1
    indexes = {"PQ16": _make_quiet_pq(faiss, d, M, 8),
               "OPQ16_PQ16": _make_quiet_opq(faiss, d, M, 8),
               "IVFPQ16": ivf}
    builds = {}
    for name, index in indexes.items():
        start = perf_counter()
        index.train(vectors[:TRAIN])
        trained = perf_counter()
        index.add(vectors)
        added = perf_counter()
        if index.ntotal != N:
            raise RuntimeError(f"Incomplete {name} index: {index.ntotal}")
        parts = {"codes": N * M, "pq_centroids": 256 * d * 4}
        if name == "OPQ16_PQ16":
            parts["rotation"] = d * d * 4
        if index is ivf:
            parts.update(ids=N * 8, coarse_centroids=NLIST * d * 4,
                         residual_tables=NLIST * M * 256 * 4 if ivf.use_precomputed_table == 1 else 0)
        builds[name] = {"train_sec": trained - start, "add_sec": added - trained,
                        "payload_bytes": parts, "search_mib": sum(parts.values()) / 2**20,
                        "refine_mib": (sum(parts.values()) + raw_bytes) / 2**20}
    return indexes, builds


@nb.njit(fastmath=False)
def raw_distances(qid, ids, metric_id, gx, gy, xy, offsets):
    """Same float64 raw metric as benchmark; never read GT to rerank."""
    a = xy[offsets[qid]:offsets[qid + 1]]
    distances = np.empty(len(ids), dtype=np.float64)
    for j, cid in enumerate(ids):
        b = xy[offsets[cid]:offsets[cid + 1]]
        distances[j] = metric2d_ieee(a, b, metric_id, gx, gy)
    return distances


def query(index, vector, qid, refine, raw):
    count = C if refine else K
    # IndexPreTransform applies OPQ here, not in offline query preparation.
    ids = (index.shortlist(qid, count) if isinstance(index, SharedScan)
           else index.search(vector, count + 1)[1][0])
    ids = ids[(ids >= 0) & (ids < N) & (ids != qid)][:count]
    if len(ids) != count:
        raise RuntimeError(f"Expected {count} non-self candidates for query {qid}, got {len(ids)}")
    if not refine:
        return ids, None
    distances = raw_distances(qid, ids, *raw)
    return ids[np.lexsort((ids, distances))[:K]], ids


class SharedScan:
    """Use the same uncompressed shared query and ADC scan in both controls."""
    def __init__(self, weights, vectors, scale):
        from trajmiq.core.eval import _weighted_adc_topk_numba
        self.lookup = _weighted_adc_topk_numba
        self.vectors = vectors
        self.w2 = weights.reshape(16, 1, 8) ** 2
        self.scale = scale.reshape(16, 1, 8)
        self.quantizer = _make_quiet_pq(faiss, 128, 16, 8)
        t = perf_counter()
        self.quantizer.train(np.ascontiguousarray(vectors[:TRAIN] * scale))
        self.trained_sec = perf_counter() - t
        t = perf_counter()
        self.codes = np.empty((N,16), np.uint8)
        for start in range(0, N, 32768):
            buf = vectors[start:start+32768] * scale
            self.codes[start:start+len(buf)] = self.quantizer.sa_encode(buf)
        self.add_sec = perf_counter() - t
        centers = faiss.vector_to_array(self.quantizer.pq.centroids).reshape(16,256,8)
        self.centers = np.divide(centers, self.scale, out=np.zeros_like(centers), where=self.scale > 0)

    def shortlist(self, qid, count):
        diff = self.vectors[qid].reshape(16,1,8) - self.centers
        lut = np.sum(self.w2 * (diff * diff), axis=-1)[None,:,:]
        return self.lookup(self.codes,lut,np.array([qid],dtype=np.int64),count)[0]


def add_shared(indexes, builds, metric, raw_bytes):
    import torch
    from trajmiq.core.head import MeasureGateBank
    from trajmiq.core.constants import METRIC_NAMES
    root = PROJECT / 'model/checkpoints/trajmiq_porto1m_s2021_shared'
    ck = torch.load(root/'stage2_shared_best.pt',map_location='cpu',weights_only=True)
    if not ck['normalizer']['preproc_hash'].startswith(HASH) or ck.get('v3_mode',False):
        raise ValueError('Incompatible shared model')
    bank = MeasureGateBank(coord_only=True,v3_mode=False)
    bank.load_state_dict({k[6:]:v for k,v in ck['model_state_dict'].items() if k.startswith('gates.')},strict=True)
    w = {m:bank.get_effective_channel_weights(m).detach().numpy().reshape(-1) for m in METRIC_NAMES}
    psi = np.load(root/'psi_shared.npy',mmap_mode='r',allow_pickle=False)
    assert psi.shape==(N,128) and psi.dtype==np.float32 and np.isfinite(psi).all()
    rms = np.sqrt(np.mean(np.stack(list(w.values())).astype(np.float64)**2,axis=0)).astype(np.float32)
    for name,scale in [('Shared',np.ones(128,np.float32)),('Shared_RMS',rms)]:
        idx=SharedScan(w[metric],psi,scale)
        indexes[name]=idx
        b=idx.codes.nbytes+idx.centers.nbytes
        builds[name]=dict(train_sec=idx.trained_sec,add_sec=idx.add_sec,search_mib=b/2**20,
                          refine_mib=(b+raw_bytes)/2**20,all_four_measures=True,
                          code_sha256=__import__('hashlib').sha256(idx.codes).hexdigest())


def benchmark(indexes, vectors, gt, raw):
    arms = [(name, refine) for name in indexes for refine in (False, True)]
    samples = {arm: [] for arm in arms}
    rng = np.random.default_rng(SEED)
    # Warm each full path, including JIT, on non-evaluation IDs. Interleave the
    # independent calls per query so no arm always runs first or last.
    for qid in (0, 1):
        for name, refine in arms:
            query(indexes[name], vectors[qid:qid + 1], qid, refine, raw)
    for qid in QIDS.tolist():
        vector = vectors[qid:qid + 1]
        rng.shuffle(arms)
        for name, refine in arms:
            index = indexes[name]
            start = perf_counter()
            top, candidates = query(index, vector, qid, refine, raw)
            ms = (perf_counter() - start) * 1000
            samples[name, refine].append((ms, top, candidates))

    results = {}
    for (name, refine), rows in samples.items():
        times, top, candidates = zip(*rows)
        hr = [len(set(pred).intersection(truth)) / K for pred, truth in zip(top, gt)]
        p50, p95, p99 = np.percentile(times, [50, 95, 99]).tolist()
        label = name + ("_refine_C250" if refine else "_search")
        results[label] = {"HR@10": float(np.mean(hr)), "mean_ms": float(np.mean(times)),
                          "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
                          "query_ms": times, "query_HR@10": hr, "top10_ids": np.stack(top).tolist()}
        if refine:
            results[label]["candidate_ids"] = np.stack(candidates).tolist()
    return results


def paired_bootstrap(results):
    # The same resampled query IDs drive every method and both outcomes.
    draws = np.random.default_rng(SEED).integers(0, Q, size=(BOOT, Q))
    deltas = {}
    for stat, field in (("HR@10", "query_HR@10"), ("mean_ms", "query_ms")):
        means = {name: np.asarray(row[field])[draws].mean(axis=1) for name, row in results.items()}
        for name, values in means.items():
            results[name][stat + "_ci95"] = np.percentile(values, [2.5, 97.5]).tolist()
        for a, b in itertools.combinations(means, 2):
            delta = deltas.setdefault(f"{b} minus {a}", {})
            delta[stat] = results[b][stat] - results[a][stat]
            delta[stat + "_ci95"] = np.percentile(means[b] - means[a], [2.5, 97.5]).tolist()
    return {"draws": BOOT, "seed": SEED, "unit": "query", "ci": "unadjusted percentile", "deltas": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", required=True, choices=tuple(METRIC_NAME_TO_ID))
    parser.add_argument("--out", type=Path, required=True, help="New JSON file (never overwritten)")
    parser.add_argument('--include-shared', action='store_true', help='Also run the shared and gate-RMS scans')
    args = parser.parse_args()
    if os.path.lexists(args.out):
        parser.error(f"Output already exists: {args.out}")
    faiss.omp_set_num_threads(1)
    nb.set_num_threads(1)
    vectors, gt, raw, inputs = load_inputs(args.metric)
    xy, offsets = raw[-2:]
    raw_bytes = xy.nbytes + offsets.nbytes
    indexes, builds = build_indexes(vectors, raw_bytes)
    if args.include_shared:
        add_shared(indexes, builds, args.metric, raw_bytes)
    results = benchmark(indexes, vectors, gt, raw)
    bootstrap = paired_bootstrap(results)
    report = {
        "metric": args.metric, "dataset": "porto_1m", "inputs": inputs,
        "n_db": N, "train_range_half_open": [0, TRAIN], "query_ids": QIDS.tolist(),
        "gt_top10_ids": gt.tolist(), "self_excluded": True, "k": K, "C": C,
        "dimension": vectors.shape[1], "pq_bytes": M, "nlist": NLIST, "nprobe": NPROBE,
        "faiss_version": faiss.__version__, "threads": 1, "batch_size": 1,
        "timing": "Independent CPU calls, shuffled per query. Includes shared LUT+selection when used; for dedicated indexes includes OPQ if applicable, FAISS top-(k+1) or "
                  "top-(C+1), self filtering/selection, and for refine raw float64 distances and "
                  "top-k (distance, ID). Excludes neural encoding, I/O, warmup/JIT, GT and scoring.",
        "memory": {"raw_csr_bytes": raw_bytes, "raw_points": len(xy), "embedding_bytes": vectors.nbytes,
                   "formula_bytes": "16*N codes + 4*256*d PQ centroids; OPQ adds 4*d*d; IVF adds "
                                    "8*N IDs + 4*nlist*d centroids + 4*nlist*16*256 if precomputed. "
                                    "Refine adds 16*raw_points + 8*(N+1) raw CSR. Serving payload only; "
                                    "not RSS, excludes metadata, allocator slack, workspace and embeddings."},
        "builds": builds, "methods": results, "paired_bootstrap": bootstrap,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False)
    print(f"Saved {args.metric} results to {args.out}")


if __name__ == "__main__":
    main()
