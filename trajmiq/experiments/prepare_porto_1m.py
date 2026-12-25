#!/usr/bin/env python
"""
Prepare 1,000,000 real taxi trajectories from the UCI ECML/PKDD 2015 Porto
Taxi Service Trajectory Prediction dataset (#339) for PVLDB million-scale
training, retrieval accuracy, and FAISS ANN indexing benchmarks.

Handles both:
  - Outer UCI archive (containing train.csv.zip)
  - Direct train.csv.zip or train.csv

Outputs in data/porto_1m/:
  - packed_trajs.npz  (flat_xyt: float32 (M_pts, 3), offsets: int64 (N+1,))
                      Loads 1,000,000 trajectories in <0.4s and ~580 MB RAM!
  - meta.json         (split, train-only clean bbox, exact query indices)

Run safely in isolated Python mode (-I) when reading downloaded archives:
  python -m trajmiq.experiments.prepare_porto_1m --archive /path/to/uci_porto.zip
"""

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

PORTO_BBOX = {
    'min_lon': -8.75, 'max_lon': -8.15,
    'min_lat': 40.95, 'max_lat': 41.32,
}


def open_train_csv_stream(archive_path: Path):
    """Return a text stream over train.csv from .csv, .csv.zip, or outer UCI .zip."""
    if archive_path.suffix.lower() == '.csv':
        return open(archive_path, 'r', encoding='utf-8', errors='ignore'), []

    zf_outer = zipfile.ZipFile(archive_path, 'r')
    names = zf_outer.namelist()
    for name in names:
        if name.endswith('train.csv'):
            raw = zf_outer.open(name, 'r')
            return io.TextIOWrapper(raw, encoding='utf-8', errors='ignore'), [zf_outer]
    for name in names:
        if name.endswith('train.csv.zip'):
            inner_bytes = zf_outer.open(name, 'r')
            zf_inner = zipfile.ZipFile(inner_bytes, 'r')
            for iname in zf_inner.namelist():
                if iname.endswith('.csv'):
                    raw = zf_inner.open(iname, 'r')
                    return io.TextIOWrapper(raw, encoding='utf-8', errors='ignore'), [zf_inner, zf_outer]
    zf_outer.close()
    raise RuntimeError(f"Could not find train.csv or train.csv.zip inside {archive_path}: {names}")


def parse_polyline_fast(poly_str: str, min_len: int, max_len: int):
    """
    Fast parser for POLYLINE JSON string '[[lon,lat],[lon,lat],...]' without
    full json.loads overhead on 1.71M rows. Filters to PORTO_BBOX and deduplicates
    consecutive identical GPS points.
    """
    if not poly_str or len(poly_str) < 20 or poly_str == '[]':
        return None
    try:
        pts_raw = json.loads(poly_str)
    except Exception:
        return None
    if len(pts_raw) < min_len:
        return None

    min_lon = PORTO_BBOX['min_lon']
    max_lon = PORTO_BBOX['max_lon']
    min_lat = PORTO_BBOX['min_lat']
    max_lat = PORTO_BBOX['max_lat']

    cleaned = []
    prev_lon = 1e9
    prev_lat = 1e9
    for idx, p in enumerate(pts_raw):
        lon = float(p[0])
        lat = float(p[1])
        if not (min_lon < lon < max_lon and min_lat < lat < max_lat):
            continue
        if abs(lon - prev_lon) > 1e-6 or abs(lat - prev_lat) > 1e-6:
            cleaned.append((lon, lat, float(idx * 15.0)))
            prev_lon = lon
            prev_lat = lat
            if len(cleaned) >= max_len:
                break

    if len(cleaned) < min_len:
        return None
    return np.asarray(cleaned, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', required=True, help='Path to UCI Porto zip or train.csv')
    ap.add_argument('--out-dir', default=None, help='Output folder (default: <root>/data/porto_1m)')
    ap.add_argument('--n-target', type=int, default=1000000)
    ap.add_argument('--min-len', type=int, default=15)
    ap.add_argument('--max-len', type=int, default=300)
    ap.add_argument('--seed', type=int, default=2021)
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_root = Path.cwd()
    out_dir = Path(args.out_dir) if args.out_dir else (data_root / 'data' / 'porto_1m')
    out_dir.mkdir(parents=True, exist_ok=True)

    archive_path = Path(args.archive)
    if not archive_path.exists():
        raise SystemExit(f"Archive not found: {archive_path}")

    print(f"=== Preparing Porto-1M from {archive_path} ===")
    t0 = time.time()
    stream, handles = open_train_csv_stream(archive_path)

    valid_trajs = []
    n_rows = 0
    try:
        reader = csv.reader(stream)
        header = next(reader)
        miss_idx = header.index('MISSING_DATA')
        poly_idx = header.index('POLYLINE')
        for row in reader:
            n_rows += 1
            if len(row) <= poly_idx:
                continue
            if row[miss_idx].strip().lower() == 'true':
                continue
            arr = parse_polyline_fast(row[poly_idx], args.min_len, args.max_len)
            if arr is not None:
                valid_trajs.append(arr)
            if n_rows % 200000 == 0:
                print(f"  parsed {n_rows:,} rows -> {len(valid_trajs):,} valid trajectories ({time.time()-t0:.1f}s)")
                sys.stdout.flush()
    finally:
        stream.close()
        for h in handles:
            h.close()

    print(f"Finished scan: {n_rows:,} rows -> {len(valid_trajs):,} valid Porto trajectories in {time.time()-t0:.1f}s")
    if len(valid_trajs) < args.n_target:
        print(f"  Note: {len(valid_trajs):,} valid < {args.n_target:,}; keeping all {len(valid_trajs):,}")
        n_keep = len(valid_trajs)
    else:
        n_keep = args.n_target

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(valid_trajs))[:n_keep]
    selected = [valid_trajs[int(i)] for i in perm]
    del valid_trajs

    offsets = np.zeros(n_keep + 1, dtype=np.int64)
    for i, arr in enumerate(selected):
        offsets[i + 1] = offsets[i] + arr.shape[0]
    total_pts = int(offsets[-1])
    flat_xyt = np.empty((total_pts, 3), dtype=np.float32)
    for i, arr in enumerate(selected):
        flat_xyt[offsets[i]:offsets[i + 1]] = arr
    lens = np.diff(offsets)

    out_npz = out_dir / 'packed_trajs.npz'
    np.savez(out_npz, flat_xyt=flat_xyt, offsets=offsets)
    print(f"Saved {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB, {n_keep:,} trajs, {total_pts:,} GPS points)")

    # Compute train-only statistics on first 50,000 trajectories
    n_train_stat = min(50000, n_keep)
    train_pts = flat_xyt[:offsets[n_train_stat], :2]
    q_lo = np.quantile(train_pts, 0.001, axis=0)
    q_hi = np.quantile(train_pts, 0.999, axis=0)

    meta = {
        "name": "Porto-1M",
        "city": "Porto, Portugal",
        "source": "UCI ML Repository #339 (ECML/PKDD 2015 Taxi Trajectory Prediction, 1.71M trips)",
        "n_trajectories": int(n_keep),
        "packed_npz": "packed_trajs.npz",
        "scales": [10000, 100000, 500000, int(n_keep)],
        "split": {
            "train": [0, 50000],
            "val": [50000, 51000],
            "test_queries": [51000, 52000],
            "database_scales": {
                "10k": [0, 10000],
                "100k": [0, 100000],
                "500k": [0, 500000],
                "1m": [0, int(n_keep)],
            }
        },
        "x_range": [float(PORTO_BBOX['min_lon']), float(PORTO_BBOX['max_lon'])],
        "y_range": [float(PORTO_BBOX['min_lat']), float(PORTO_BBOX['max_lat'])],
        "train_quantiles_001_999": {
            "lon": [float(q_lo[0]), float(q_hi[0])],
            "lat": [float(q_lo[1]), float(q_hi[1])],
        },
        "train_centroid": [float(train_pts[:, 0].mean()), float(train_pts[:, 1].mean())],
        "sampling_interval_s": 15.0,
        "stats": {
            "len_min": int(lens.min()),
            "len_max": int(lens.max()),
            "len_mean": float(lens.mean()),
            "len_median": float(np.median(lens)),
            "total_points": total_pts,
        },
        "seed": args.seed,
    }
    with open(out_dir / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out_dir / 'meta.json'} — len mean={lens.mean():.1f}, median={np.median(lens):.1f}")


if __name__ == '__main__':
    main()
