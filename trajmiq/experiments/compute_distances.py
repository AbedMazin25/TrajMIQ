#!/usr/bin/env python
"""
Compute pairwise distance matrix for a dataset (fast Numba kernels).

Backends:  hausdorff, dtw -- both via Numba-jitted 2D kernels in
           trajmiq/experiments/_distance_kernels.py

Workers share trajectories via per-worker initializer (no per-task pickle).

Output:    data/<dataset>/dis_<metric>.pkl  (float32, (N, N) numpy).

Usage:
    python -m trajmiq.experiments.compute_distances --dataset porto    --metric dtw
    python -m trajmiq.experiments.compute_distances --dataset tdrive   --metric hausdorff
    python -m trajmiq.experiments.compute_distances --dataset geolife  --metric dtw
"""

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
V3_ROOT  = Path.cwd()


def _to_xy(traj):
    return np.ascontiguousarray(
        np.asarray([[p[0], p[1]] for p in traj], dtype=np.float64))


# Per-worker globals
_ALL_XY = None
_METRIC_NAME = None
_GAP_XY = (0.0, 0.0)


def _init_worker(traj_pkl_path, metric, gx, gy):
    global _ALL_XY, _METRIC_NAME, _GAP_XY
    from trajmiq.experiments._distance_kernels import warmup
    warmup()
    with open(traj_pkl_path, 'rb') as f:
        trajs = pickle.load(f)
    _ALL_XY = [_to_xy(t) for t in trajs]
    _METRIC_NAME = metric
    _GAP_XY = (float(gx), float(gy))


def _row_task(i):
    from trajmiq.experiments._distance_kernels import dtw2d, hausdorff2d, frechet2d, erp2d
    a = _ALL_XY[i]
    n = len(_ALL_XY)
    row = np.zeros(n - i, dtype=np.float32)
    m = _METRIC_NAME
    gx, gy = _GAP_XY
    if m == 'dtw':
        for k, j in enumerate(range(i, n)):
            if j != i:
                row[k] = dtw2d(a, _ALL_XY[j])
    elif m == 'hausdorff':
        for k, j in enumerate(range(i, n)):
            if j != i:
                row[k] = hausdorff2d(a, _ALL_XY[j])
    elif m == 'frechet':
        for k, j in enumerate(range(i, n)):
            if j != i:
                row[k] = frechet2d(a, _ALL_XY[j])
    elif m == 'erp':
        for k, j in enumerate(range(i, n)):
            if j != i:
                row[k] = erp2d(a, _ALL_XY[j], gx, gy)
    return i, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['porto', 'tdrive', 'geolife'])
    ap.add_argument('--metric',  required=True, choices=['hausdorff', 'dtw', 'frechet', 'erp'])
    ap.add_argument('--workers', type=int, default=max(1, min(64, os.cpu_count() - 4)))
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--subset', type=int, default=0)
    ap.add_argument('--train-end', type=int, default=0,
                    help='Upper index of training split for leak-free ERP gap centroid (0 = auto from meta.json)')
    args = ap.parse_args()

    data_dir = V3_ROOT / 'data' / args.dataset
    meta_path = data_dir / 'meta.json'
    if not meta_path.exists():
        raise SystemExit(f"meta.json missing: {meta_path}")
    with open(meta_path) as f:
        meta = json.load(f)
    traj_pkl = data_dir / meta.get('traj_pkl', 'trajs_10000.pkl')
    out_path = data_dir / f'dis_{args.metric}.pkl'
    if args.subset > 0:
        out_path = data_dir / f'dis_{args.metric}_subset{args.subset}.pkl'

    if out_path.exists() and not args.overwrite:
        print(f"[skip] {out_path} exists. Use --overwrite to recompute.")
        return

    # Subset support
    if args.subset > 0:
        with open(traj_pkl, 'rb') as f:
            trajs = pickle.load(f)
        sub_pkl = data_dir / f'_subset_{args.subset}.pkl'
        with open(sub_pkl, 'wb') as f:
            pickle.dump(trajs[:args.subset], f)
        worker_pkl = sub_pkl
        n = args.subset
    else:
        worker_pkl = traj_pkl
        with open(traj_pkl, 'rb') as f:
            trajs = pickle.load(f)
        n = len(trajs)

    print(f"=== Computing {args.metric.upper()} for {args.dataset} ===")
    print(f"  trajectories : {worker_pkl}")
    print(f"  N            : {n}")
    print(f"  pairs        : {n*(n-1)//2:,}")
    print(f"  workers      : {args.workers}")
    print(f"  output       : {out_path}")

    gx, gy = 0.0, 0.0
    if args.metric == 'erp':
        from trajmiq.experiments._distance_kernels import compute_train_centroid
        train_end = args.train_end if args.train_end > 0 else int(meta.get('split', {}).get('train', [0, int(0.6 * n)])[1])
        train_end = min(train_end, n)
        gx, gy = compute_train_centroid(trajs[:n], train_end)
        print(f"  erp gap (gx, gy) from train[:{train_end}]: ({gx:.6f}, {gy:.6f})")
    sys.stdout.flush()

    from trajmiq.experiments._distance_kernels import warmup
    warmup()

    matrix = np.zeros((n, n), dtype=np.float32)
    t0 = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(worker_pkl), args.metric, gx, gy),
    ) as ex:
        futs = [ex.submit(_row_task, i) for i in range(n)]
        for f in tqdm(as_completed(futs), total=n, desc=args.metric):
            i, row = f.result()
            matrix[i, i:] = row
            matrix[i:, i] = row

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min ({elapsed:.0f} s)")
    print(f"  range  : [{matrix.min():.4f}, {matrix.max():.4f}]")
    print(f"  mean   : {matrix.mean():.4f}")
    print(f"  median : {float(np.median(matrix)):.4f}")
    print(f"  diag   : {float(np.diag(matrix).mean()):.6f} (should be ~0)")

    print(f"Saving to {out_path}...")
    with open(out_path, 'wb') as f:
        pickle.dump(matrix, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  saved ({out_path.stat().st_size/1e6:.0f} MB)")

    if args.subset <= 0:
        meta['distances'].setdefault(args.metric, {})
        entry_upd = {
            'path': out_path.name,
            'dtype': 'float32',
            'shape': list(matrix.shape),
            'max':   float(matrix.max()),
            'mean':  float(matrix.mean()),
            'median': float(np.median(matrix)),
            'status': 'ready',
            'compute_minutes': round(elapsed/60, 1),
            'computed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        if args.metric == 'erp':
            entry_upd['gap_point'] = [float(gx), float(gy)]
        meta['distances'][args.metric].update(entry_upd)
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        print(f"  meta.json updated.")

    if args.subset > 0:
        try: os.remove(worker_pkl)
        except OSError: pass


if __name__ == '__main__':
    main()
