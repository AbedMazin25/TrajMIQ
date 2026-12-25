#!/usr/bin/env python3
"""CPU-only PQ comparison on a frozen v3p2 joint encoder, from the repository root.

    python -m trajmiq.experiments.equal_budget --dataset porto --seed 2021 \
        --out results/trajmiq/equal_budget_porto_s2021.json

One JSON per run, keyed by setting. Budgets count gallery codes only, not
codebooks, gates, IDs, raw trajectories or the encoder. Queries are uncompressed.
Exact reranking uses stored raw trajectory distances, not embedding distances;
it measures candidate coverage, not the cost of computing those distances live.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

# The standalone benchmark is CPU-only. Importing the selection kernels must
# not change visibility or thread counts in a training process.
if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"

import faiss
import numba as nb
import numpy as np
import torch

from trajmiq.core.constants import METRIC_NAMES, NUM_HEAD_BLOCKS
from trajmiq.core.head import MeasureGateBank
from trajmiq.training import load_gt_distance_matrix

D, TRAIN, VAL, N = 128, 6000, 7000, 10000
K, C, BATCH, BOOT = 10, 250, 128, 10000
SPLITS = {"val_vs_trainval": (TRAIN, VAL), "test_vs_all": (VAL, N)}
SCORES = ("pure_hr10", "reranked_recall10_at_250")
LAYOUT = {4: "groups 4 blocks", 8: "groups 2 blocks", 16: "one block",
          32: "half block", 64: "quarter block"}


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


@torch.no_grad()
def load_joint(dataset, seed):
    run_id = f"trajmiq_v3p2_{dataset}_s{seed}_shared"
    root = Path("model/checkpoints") / run_id
    path = root / "stage2_shared_best.pt"
    psi = np.load(root / "psi_shared.npy", allow_pickle=False)
    if psi.shape != (N, D) or psi.dtype != np.float32 or not np.isfinite(psi).all():
        raise ValueError(f"Expected finite float32 Psi[{N},{D}] in {root}")

    # metrics_shared.json has evaluations, not effective channel multipliers.
    # Map the checkpoint lazily; instantiate only the gate bank, including masks.
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (ck["metric"] != "shared" or ck["seed"] != seed or ck["embed_dim"] != D
            or not ck["v3_mode"] or list(ck["normalizer"]["train_range"]) != [0, TRAIN]
            or any(ck[k] for k in ("disable_measure_gates", "sphere_l2_ablation",
                                   "posthoc_dense_ablation", "zero_mass_blocks", "zero_dyadic_blocks"))):
        raise ValueError(f"Incompatible shared checkpoint: {path}")
    metrics = Path("results/trajmiq") / run_id / "metrics_shared.json"
    if metrics.is_file():
        saved = json.loads(metrics.read_text(encoding="utf-8"))
        expected = dict(run_id=run_id, dataset=dataset, seed=seed, embed_dim=D,
                        stage1_ckpt_hash=ck["stage1_ckpt_hash"], preproc_hash=ck["normalizer"]["preproc_hash"])
        if any(saved[k] != v for k, v in expected.items()):
            raise ValueError(f"Metadata mismatch between {metrics} and {path}")
    bank = MeasureGateBank(d_sub=D // NUM_HEAD_BLOCKS, coord_only=ck["coord_only"], v3_mode=True)
    bank.load_state_dict({k[len("gates."):]: v for k, v in ck["model_state_dict"].items()
                          if k.startswith("gates.")}, strict=True)
    weights = {m: bank.get_effective_channel_weights(m).numpy().reshape(D) for m in METRIC_NAMES}
    if any(not np.isfinite(w).all() or np.any(w < 0) or not w.any() for w in weights.values()):
        raise ValueError("Invalid channel weights")
    info = dict(run_id=run_id, checkpoint=str(path), epoch=ck["epoch"], coord_only=ck["coord_only"],
                stage1_ckpt_hash=ck["stage1_ckpt_hash"], preproc_hash=ck["normalizer"]["preproc_hash"],
                metrics_metadata_checked=metrics.is_file(), psi_sha256=digest(psi),
                gate_source="strict gates.* from model_state_dict", weights={m: w.tolist() for m, w in weights.items()})
    return psi, weights, info


def fit_pq(vectors, m, seed):
    x = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexPQ(D, m, 8)
    cp = index.pq.cp
    cp.seed, cp.niter, cp.nredo = seed, 25, 1
    cp.min_points_per_centroid = 1  # Same small training split for every arm (6000 < 39*256).
    index.pq.cp = cp
    index.train(x[:TRAIN])
    codes = index.sa_encode(x)
    book = faiss.vector_to_array(index.pq.centroids).reshape(m, 256, D // m)
    if codes.shape != (N, m) or codes.dtype != np.uint8 or not np.isfinite(book).all():
        raise ValueError(f"Invalid PQ{m} index")
    return codes, book


@nb.njit(fastmath=False)
def lookup_select(codes, luts, first_query, k):
    """Single-thread exact ADC scan, sorted top k by (float32 distance, ID)."""
    ids = np.empty((len(luts), k), dtype=np.int64)
    for i in range(len(luts)):
        # Negated keys put the worst distance / largest tied ID at the root.
        heap = [(np.float32(-np.inf), np.int64(-1)) for _ in range(k)]
        for j in range(len(codes)):
            if j == first_query + i:
                continue
            distance = np.float32(0)
            for b in range(codes.shape[1]):
                distance += luts[i, b, codes[j, b]]
            # IDs arrive in increasing order: a tie cannot replace the root.
            if distance < -heap[0][0]:
                heapq.heapreplace(heap, (-distance, -j))
        for r in range(k - 1, -1, -1):
            ids[i, r] = -heapq.heappop(heap)[1]
    return ids


def true_neighbors(gt, start, stop):
    result = np.empty((stop - start, K), dtype=np.int64)
    for i, q in enumerate(range(start, stop)):
        row = gt[q, :stop].copy()
        row[q] = 0
        if not np.isfinite(row).all() or (row < 0).any():
            raise ValueError(f"Invalid raw distances at query {q}")
        row[q] = np.inf
        # Resolve the kth-boundary tie before truncation, in increasing ID order.
        cutoff = np.partition(row, K - 1)[K - 1]
        better = np.flatnonzero(row < cutoff)
        tied = np.flatnonzero(row == cutoff)[:K - len(better)]
        result[i] = np.concatenate((better, tied))  # set only, no rank needed
    return result


def evaluate(codes, book, phi, gt, truth, start, stop):
    """Book and queries are both in the requested measure's weighted space."""
    m = book.shape[0]
    gallery = codes[:stop]
    hits = np.empty((stop - start, 2), dtype=np.int16)
    elapsed = {K: 0, C: 0}
    for lo in range(start, stop, BATCH):
        hi = min(lo + BATCH, stop)
        rows = slice(lo - start, hi - start)
        diff = phi[lo:hi].reshape(-1, m, 1, D // m) - book[None, :, :, :]
        luts = np.square(diff, out=diff).sum(axis=-1, dtype=np.float32)
        if not np.isfinite(luts).all() or luts.max() >= np.finfo(np.float32).max / m:
            raise ValueError("Unsafe ADC distance range")
        # Independent scans, not a top-10 latency inferred from the C=250 search.
        # Validation runs first, warming the JIT; only test timings are reported.
        chosen = {}
        for k in (K, C):
            t0 = perf_counter_ns()
            ids = lookup_select(gallery, luts, lo, k)
            elapsed[k] += perf_counter_ns() - t0
            chosen[k] = ids
        pure, candidates = chosen[K], chosen[C]
        if not np.array_equal(pure, candidates[:, :K]):
            raise RuntimeError("Inconsistent ADC prefixes")
        raw = gt[np.arange(lo, hi)[:, None], candidates]
        order = np.lexsort((candidates, raw), axis=1)[:, :K]
        reranked = np.take_along_axis(candidates, order, axis=1)
        for col, pred in enumerate((pure, reranked)):
            hits[rows, col] = (pred[:, :, None] == truth[rows, None, :]).any(axis=2).sum(axis=1)
    ms = {f"top{k}": ns / (stop - start) / 1e6 for k, ns in elapsed.items()}
    return hits / K, ms


def erp_block_errors(codes, book, phi):
    """Per-test-trajectory MSE in each original 8-channel ERP-weighted block."""
    reconstructed = book[np.arange(len(book)), codes[VAL:]].reshape(-1, D)
    residual = reconstructed.astype(np.float64) - phi[VAL:]
    return np.square(residual.reshape(-1, NUM_HEAD_BLOCKS, D // NUM_HEAD_BLOCKS)).mean(axis=2)


def add_paired_intervals(settings, test, seed):
    # Each column is a paired difference on the same test trajectory. Resample
    # its ID once for all four measures, the macro mean and all ERP blocks.
    pairs = []
    for name, row in settings.items():
        same = f"shared_{row['total_code_bytes_per_trajectory']}B"
        for base in dict.fromkeys((same, "shared_16B")):
            if name != base:
                pairs.append((name, base))
    columns = [(m, s) for m in (*METRIC_NAMES, "macro") for s in SCORES]
    columns += [("erp_block_mse", f"B{b}") for b in range(NUM_HEAD_BLOCKS)]
    delta = np.column_stack([test[name] - test[base] for name, base in pairs])
    n = len(delta)
    rng = np.random.default_rng(seed)
    draws = np.empty((BOOT, delta.shape[1]))
    for lo in range(0, BOOT, BATCH):
        size = min(BATCH, BOOT - lo)
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=size)
        draws[lo:lo + size] = counts @ delta / n
    means = delta.mean(axis=0)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    for i, (name, base) in enumerate(pairs):
        record = {}
        for j, (group, metric) in enumerate(columns):
            pos = i * len(columns) + j
            record.setdefault(group, {})[metric] = dict(delta=means[pos], ci95=[low[pos], high[pos]])
        settings[name].setdefault("paired_test_minus", {})[base] = record


def run(dataset, seed):
    psi, weights, source = load_joint(dataset, seed)
    w_all = np.stack(list(weights.values())).astype(np.float64)
    rms = np.sqrt(np.mean(w_all ** 2, axis=0)).astype(np.float32)
    settings, shared, test = {}, {}, {}
    for mode, sizes in (("shared", (16, 32, 64)), ("shared_rms", (16,)), ("per_measure", (4, 8, 16))):
        for m in sizes:
            name = f"{mode}_{m}B"
            count = len(METRIC_NAMES) if mode == "per_measure" else 1
            settings[name] = dict(mode=mode, M=m, dimensions_per_subquantizer=D // m,
                                  contiguous_layout=LAYOUT[m], index_count=count,
                                  total_code_bytes_per_trajectory=count * m,
                                  total_codebook_bytes=count * D * 256 * 4,
                                  val_vs_trainval={}, test_vs_all={}, cpu_lookup_select_ms_per_test_query={})
            test[name] = {}
            if count == 1:
                shared[name] = fit_pq(psi * rms if mode == "shared_rms" else psi, m, seed)

    source["gt_float32_sha256"] = {}
    for metric in METRIC_NAMES:
        gt = load_gt_distance_matrix(dataset, metric, Path("data"))
        if gt.shape != (N, N):
            raise ValueError(f"Expected {N}x{N} GT for {metric}, got {gt.shape}")
        source["gt_float32_sha256"][metric] = digest(gt)
        truth = {key: true_neighbors(gt, *bounds) for key, bounds in SPLITS.items()}
        w = weights[metric]
        phi = np.ascontiguousarray(psi * w)
        for name, row in settings.items():
            m = row["M"]
            if name in shared:
                codes, centroids = shared[name]
                # Fuse inverse RMS transform with the gate. A channel with
                # zero RMS is masked for every measure and contributes zero.
                scale = w
                if row["mode"] == "shared_rms":
                    scale = np.divide(w, rms, out=np.zeros_like(w), where=rms > 0)
                book = centroids * scale.reshape(m, 1, D // m)
            else:
                codes, book = fit_pq(phi, m, seed)
            for split, (start, stop) in SPLITS.items():
                values, times = evaluate(codes, book, phi, gt, truth[split], start, stop)
                row[split][metric] = dict(zip(SCORES, values.mean(axis=0).tolist()))
                if split == "test_vs_all":
                    test[name][metric] = values
                    row["cpu_lookup_select_ms_per_test_query"][metric] = times
            if metric == "erp":
                errors = erp_block_errors(codes, book, phi)
                row["erp_block_mse"] = {f"B{b}": v for b, v in enumerate(errors.mean(axis=0).tolist())}
                test[name]["erp_block_mse"] = errors
            print(f"{dataset} {metric} {name}: {row['test_vs_all'][metric]}", flush=True)
        del gt
    for name, row in settings.items():
        scores = [test[name][m] for m in METRIC_NAMES]
        test[name] = np.column_stack([*scores, np.mean(scores, axis=0), test[name]["erp_block_mse"]])
        for split in SPLITS:
            row[split]["macro"] = {s: float(np.mean([row[split][m][s] for m in METRIC_NAMES])) for s in SCORES}
    add_paired_intervals(settings, test, seed)
    return dict(dataset=dataset, seed=seed, source=source, settings=settings,
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, faiss=faiss.__version__,
                              numba=nb.__version__, torch=torch.__version__),
                protocol=dict(
                    D=D, measures=METRIC_NAMES, fit_ids=[0, TRAIN],
                    splits={s: dict(queries=[a, b], gallery=[0, b]) for s, (a, b) in SPLITS.items()},
                    id_ranges="zero-based half-open; exclude self; no validation tuning",
                    pq=dict(bits=8, niter=25, nredo=1, seed=seed, min_points_per_centroid=1,
                            note="Contiguous dimensions, no OPQ. 6000 training rows < Faiss recommendation 39*256."),
                    budget="uint8 gallery codes only; excludes codebooks, IDs, gates, encoder and raw data",
                    spaces="Fit/encode shared: Psi; per_measure: w*Psi; shared_rms: s*Psi, s=sqrt(mean_m w^2). "
                           "ADC queries w*Psi; centroids multiplied by w, 1, w/s respectively (0 at s=0).",
                    ties="Ascending (float32 distance, global ID) for ADC, GT and exact reranking, including cutoffs",
                    retrieval="Fraction of raw GT top 10 in ADC top 10 or raw-GT-reranked top 10 of ADC top 250. "
                              "The latter equals GT top-10 coverage at 250. Macro = equal measure mean.",
                    erp_block_mse="Mean squared ERP-weighted reconstruction error per channel on test IDs, B0..B15",
                    timing=f"One CPU thread; warm ADC code lookup + sorted selection only, separate scans, batch {BATCH}. "
                           "Excludes LUT construction, fit, encoding, JIT, GT, reranking and scoring; wall times vary.",
                    bootstrap=dict(seed=seed, replicates=BOOT, method="Paired test-ID percentile 95%, shared draws "
                                   "across measures; setting minus named plain shared. Pointwise, conditional on "
                                   "this encoder/gallery, not seed variability.")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("porto", "tdrive", "geolife"))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--out", required=True, type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args()
    if not 0 <= args.seed < 2 ** 31:
        parser.error("--seed must be a nonnegative signed 32-bit integer")
    if args.out.exists():
        parser.error(f"Refusing to overwrite {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(1)
    payload = json.dumps(run(args.dataset, args.seed), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
