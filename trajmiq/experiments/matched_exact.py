#!/usr/bin/env python3
"""Matched single-thread exact top-10, from raw XY to ordered IDs.

From the repository root: python -m trajmiq.experiments.matched_exact --metric dtw --queries 100 --out exact.json
Porto uses the first Q of benchmark's default 200 tail requests (the cold
PackedSTR timing window); --queries 10 takes the same window's first ten.
GeoLife uses the last Q IDs as in exact_cpu. No GT or model caches.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

# Override (not setdefault) before importing NumPy, Numba or torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()
from trajmiq.experiments.exact_cpu import METRIC_ID, _brute_force_1t_topk, _linear_lb_ea_topk
from trajmiq.core.exact_bnb import PackedSTRTreeIndex, metric2d_ieee
from trajmiq.core.preprocess import IsotropicNormalizer, load_raw_dataset

K, SEED, BOOT = 10, 2021, 10_000
METHODS = ("raw", "linear_lb_ea", "packedstr_cold")


@nb.njit(fastmath=False)
def linear_top10(q, qid, xy, offsets, n_db, mbr, endpts, mass, pivots, pivot_dists, mid, gx, gy):
    # Charge the linear scan for online query summaries and ERP pivot distances
    # just like query_single. Never look up the query's precomputed database row.
    q_mbr = np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
    q_mass = 0.0
    if mid == 3:
        for i in range(len(q)):
            dx, dy = q[i, 0] - gx, q[i, 1] - gy
            q_mass += math.sqrt(dx * dx + dy * dy)
    q_piv = np.empty(len(pivots), dtype=np.float64)
    for p, pid in enumerate(pivots):
        q_piv[p] = metric2d_ieee(q, xy[offsets[pid]:offsets[pid + 1]], mid, gx, gy)
    ids, distances, calls = _linear_lb_ea_topk(
        q, q_mbr, q_mass, q_piv, qid, xy, offsets, n_db, mbr, endpts, mass, pivot_dists,
        mid, gx, gy, K,
    )
    return ids, distances, calls + len(pivots)


def search(method, idx, qid):
    xy, offsets = idx.flat_xy, idx.offsets
    q = xy[offsets[qid]:offsets[qid + 1]]
    if method == "packedstr_cold":
        ids, calls = idx.query_single(q, k_top=K, exclude_id=qid, init_cands=None)
        return ids, None, calls
    # Both R3 kernels visit candidates in ascending ID order and insert only
    # strictly smaller distances, retaining smaller IDs at every tie, even at K.
    if method == "raw":
        ids, distances = _brute_force_1t_topk(
            q, qid, xy, offsets, idx.n_db, idx.metric_id, idx.gx, idx.gy, K,
        )
        return ids, distances, idx.n_db - int(qid < idx.n_db)
    return linear_top10(q, qid, xy, offsets, idx.n_db, idx.mbr, idx.endpts, idx.erp_mass,
                        idx.pivot_ids, idx.db_pivot_dists, idx.metric_id, idx.gx, idx.gy)


def benchmark(idx, query_ids):
    methods = {m: dict(query_ms=[], top10_ids=[], distance_calls=[]) for m in METHODS}
    methods["raw"]["top10_distances"] = []
    rng = np.random.default_rng(SEED)
    order = []
    for i, qid in enumerate(query_ids, 1):
        arms = list(METHODS)
        rng.shuffle(arms)
        order.append(arms)
        for method in arms:
            start = perf_counter_ns()
            ids, distances, calls = search(method, idx, qid)
            ms = (perf_counter_ns() - start) / 1e6
            row = methods[method]
            row["query_ms"].append(ms)
            row["top10_ids"].append(ids.tolist())
            row["distance_calls"].append(int(calls))
            if method == "raw":
                row["top10_distances"].append(distances.tolist())

        ref = methods["raw"]["top10_ids"][-1]
        d = methods["raw"]["top10_distances"][-1]
        if (len(ref) != K or len(set(ref)) != K or qid in ref or min(ref) < 0 or max(ref) >= idx.n_db
                or not np.isfinite(d).all() or list(zip(d, ref)) != sorted(zip(d, ref))):
            raise RuntimeError(f"Invalid binary64 reference for query {qid}: {ref}, {d}")
        for method in METHODS[1:]:
            actual = methods[method]["top10_ids"][-1]
            if actual != ref:
                raise RuntimeError(f"Ordered top-10 ID mismatch for query {qid}: raw={ref}, {method}={actual}")
        times = " ".join(f"{m}={methods[m]['query_ms'][-1]:.3f}ms" for m in METHODS)
        print(f"[{i}/{len(query_ids)}] query={qid} {times}", flush=True)

    for row in methods.values():
        ms = row["query_ms"]
        p50, p95, p99 = np.percentile(ms, [50, 95, 99]).tolist()
        row.update(mean_ms=float(np.mean(ms)), p50_ms=p50, p95_ms=p95, p99_ms=p99)
    return methods, order


def paired_intervals(methods):
    # Each resampled row is a whole matched query block across all methods.
    times = {m: np.asarray(row["query_ms"]) for m, row in methods.items()}
    n = len(times["raw"])
    draws = np.random.default_rng(SEED).integers(0, n, size=(BOOT, n))
    means = {m: t[draws].mean(axis=1) for m, t in times.items()}

    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()

    results = {}
    for a, b in (("raw", "packedstr_cold"), ("linear_lb_ea", "packedstr_cold"), ("raw", "linear_lb_ea")):
        x, y = times[a], times[b]
        ratios = x / y
        results[f"{a}_over_{b}"] = dict(
            ratio_of_means=float(x.mean() / y.mean()), ratio_of_means_ci95=ci(means[a] / means[b]),
            query_ratios=ratios.tolist(), mean_query_ratio=float(ratios.mean()),
            mean_query_ratio_ci95=ci(ratios[draws].mean(axis=1)),
            mean_delta_ms=float((x - y).mean()), mean_delta_ms_ci95=ci(means[a] - means[b]),
        )
    return results


def memory(idx):
    raw = int(idx.offsets[idx.n_db]) * 16 + (idx.n_db + 1) * 8
    aux = {k: v.nbytes for k, v in vars(idx).items()
           if isinstance(v, np.ndarray) and k not in ("flat_xy", "offsets")}
    linear = sum(aux[k] for k in ("mbr", "endpts", "erp_mass", "pivot_ids", "db_pivot_dists"))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(raw_csr_bytes=raw, linear_aux_bytes=linear, packedstr_aux_bytes=sum(aux.values()),
                process_peak_rss_bytes=int(peak) * (1 if sys.platform == "darwin" else 1024),
                scope="Persistent NumPy payload: DB XY+offsets plus each method's auxiliary arrays. "
                      "Linear shares a subset of PackedSTR arrays; do not sum. Excludes external queries, "
                      "workspaces and allocator overhead. RSS is the process high-water mark including "
                      "loading, JIT, construction and all arms, not per-method memory.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("porto_1m", "geolife"), default="porto_1m")
    parser.add_argument("--metric", choices=tuple(METRIC_ID), required=True)
    parser.add_argument("--queries", type=int, default=100, help="Number of paired requests (1–100)")
    parser.add_argument("--query-start", type=int, help="Override first ID within the held-out test split")
    parser.add_argument("--out", type=Path, required=True, help="New JSON path; never overwritten")
    args = parser.parse_args()
    if not 1 <= args.queries <= 100:
        parser.error("--queries must be in [1, 100]")
    if os.path.lexists(args.out):
        parser.error(f"Refusing to overwrite {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    nb.set_num_threads(1)
    threads = dict(numba=nb.get_num_threads(), torch=torch.get_num_threads(),
                   torch_interop=torch.get_num_interop_threads())
    if set(threads.values()) != {1} or nb.config.DISABLE_JIT:
        raise RuntimeError(f"Requires one CPU thread and enabled Numba JIT: {threads}")

    porto = args.dataset == "porto_1m"
    n_db, train_end = (1_000_000, 50_000) if porto else (10_000, 6000)
    corpus = load_raw_dataset(PROJECT / "data", args.dataset)
    n_total = len(corpus)
    if n_total != n_db:
        raise ValueError(f"Unexpected {args.dataset} corpus size: {n_total}")
    # The 1M scaling benchmark reserves the last 200 records, distinct from
    # the smaller metadata evaluation split [51000,52000). Never substitute IDs.
    test_lo, test_hi = (n_db - 200, n_db) if porto else corpus.split['test']
    start = args.query_start if args.query_start is not None else (test_lo if porto else test_hi - args.queries)
    if start < max(test_lo, train_end) or start + args.queries > min(test_hi, n_total):
        parser.error(f"Queries must be within the held-out test split [{test_lo}, {test_hi})")
    query_ids = list(range(start, start + args.queries))
    xy, offsets = corpus.slice_xy_packed()
    if (offsets[0] != 0 or offsets[-1] != len(xy) or np.any(np.diff(offsets) <= 0)
            or not np.isfinite(xy).all()):
        raise ValueError("Expected nonempty trajectories with finite raw coordinates and valid CSR offsets")
    norm = IsotropicNormalizer.fit_on_train(corpus, train_range=(0, train_end))
    if porto and norm.preproc_hash != 'e2175191e91dfdf2':
        raise ValueError(f'Unexpected Porto-1M preprocessing hash: {norm.preproc_hash}')
    del corpus
    gx, gy = norm.erp_gap

    # Compile the builder and all three complete request paths on a tiny train
    # prefix. This also warms the ERP pivot table kernel without a second 1M build.
    warm = PackedSTRTreeIndex(xy, offsets, 64, args.metric, gx, gy, train_end=64, fanout=16)
    for method in METHODS:
        search(method, warm, 0)
    del warm
    print(f"Building {args.metric} PackedSTR on {n_db} trajectories (one thread)", flush=True)
    t0 = perf_counter_ns()
    idx = PackedSTRTreeIndex(xy, offsets, n_db, args.metric, gx, gy, train_end=train_end, fanout=16)
    build_sec = (perf_counter_ns() - t0) / 1e9
    methods, order = benchmark(idx, query_ids)
    report = dict(
        dataset=args.dataset, metric=args.metric, n_db=n_db, n_total=n_total, k=K,
        train_range_half_open=[0, train_end], preproc_hash=norm.preproc_hash, erp_gap=norm.erp_gap,
        queries=args.queries, query_ids=query_ids, paired_order=order, self_excluded=True,
        device="cpu", threads=threads, batch_size=1, seed=SEED, ordered_ids_match=True,
        reference="R3 exhaustive metric2d_ieee binary64 scan with streaming (distance, ID) selection; no GT cache.",
        timing="One serial request per method per ID in shuffled method order. Includes raw query slicing, "
               "online summaries/pivots where applicable, distance evaluation and ordered non-self top-10 "
               "selection. Cold means no initial candidates, not flushed hardware caches. Excludes loading, "
               "JIT warmup, index construction, validation and reporting. Arrays follow query_ids. "
               "Distance calls include abandoned evaluations and online ERP pivot distances.",
        build=dict(packedstr_sec=build_sec, fanout=idx.fanout, erp_pivot_ids=idx.pivot_ids.tolist(),
                   erp_pivot_distance_calls=idx.init_oracle_calls,
                   scope="Post-JIT constructor including summaries and ERP table. Raw has no build; "
                         "linear reuses summaries and ERP table, no separate build timed."),
        methods=methods, paired=paired_intervals(methods),
        bootstrap=dict(draws=BOOT, seed=SEED, scope="Paired query-ID percentile 95% intervals, fixed corpus "
                       "and index; not repeat-run variability. Delta = numerator minus denominator."),
        memory=memory(idx),
    )
    payload = json.dumps(report, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    ratio = report["paired"]["raw_over_packedstr_cold"]
    print(f"Ordered IDs match. Raw / PackedSTR mean latency: {ratio['ratio_of_means']:.3f}x "
          f"(95% CI {ratio['ratio_of_means_ci95']}); saved {args.out}")


if __name__ == "__main__":
    main()
