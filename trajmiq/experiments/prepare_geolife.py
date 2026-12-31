#!/usr/bin/env python
"""
Prepare GeoLife dataset → data/geolife/trajs_10000.pkl + meta.json.

Expected input: extracted "Geolife Trajectories 1.3" folder in data/geolife/.

Pipeline (follows TrajCL / T-JEPA convention):
  1. Walk all user Trajectory/*.plt files
  2. Each .plt: (lat, lon, alt, days, date, time) — keep (lon, lat, unix_t)
  3. Segment each .plt by 10-min time gaps (TrajCL convention)
  4. Filter by Beijing bbox  (lon 115.7..117.4, lat 39.4..41.6)
  5. Filter by length: keep 20 <= len <= 500 (we'll subsample to 200 in loader)
  6. Sample uniformly to 10K trajectories
  7. Save as List[List[(lon, lat, t)]]
  8. Write meta.json with x_range, y_range, etc.

Usage:
    python -m trajmiq.experiments.prepare_geolife [--n_target 10000] [--bbox beijing]
"""

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
V3_ROOT  = Path.cwd()

# Beijing bounding box (TrajCL / T-JEPA convention)
BEIJING_BBOX = {
    'min_lon': 115.7, 'max_lon': 117.4,
    'min_lat': 39.4,  'max_lat': 41.6,
}


def parse_plt(path):
    """
    Parse a .plt file → list of (lon, lat, unix_t).
    .plt header is 6 lines; data lines: lat,lon,0,alt,days,date,time
    """
    pts = []
    with open(path, 'r', errors='ignore') as f:
        for _ in range(6):
            f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 7:
                continue
            try:
                lat = float(parts[0])
                lon = float(parts[1])
                # parts[5] = YYYY-MM-DD, parts[6] = HH:MM:SS
                dt = datetime.strptime(parts[5] + ' ' + parts[6], '%Y-%m-%d %H:%M:%S')
                t = dt.timestamp()
                pts.append((lon, lat, t))
            except (ValueError, IndexError):
                continue
    return pts


def segment_by_gap(points, gap_minutes=10):
    """Split a stream of (lon, lat, t) into sub-trajectories whenever gap exceeds threshold."""
    if not points:
        return []
    gap = gap_minutes * 60
    segments = []
    cur = [points[0]]
    for p in points[1:]:
        if p[2] - cur[-1][2] > gap:
            if len(cur) >= 2:
                segments.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if len(cur) >= 2:
        segments.append(cur)
    return segments


def filter_bbox(traj, bbox):
    """Keep only points inside the bounding box."""
    return [p for p in traj
            if bbox['min_lon'] < p[0] < bbox['max_lon']
            and bbox['min_lat'] < p[1] < bbox['max_lat']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root',     default=None,
                    help="Folder containing 'Geolife Trajectories 1.3'. "
                         "Default: data/geolife/Geolife Trajectories 1.3/Data/")
    ap.add_argument('--n_target', type=int, default=10000)
    ap.add_argument('--min_len',  type=int, default=20)
    ap.add_argument('--max_len',  type=int, default=500)
    ap.add_argument('--gap_min',  type=int, default=10)
    ap.add_argument('--seed',     type=int, default=2021)
    args = ap.parse_args()

    out_dir = V3_ROOT / 'data' / 'geolife'
    if args.root:
        root = Path(args.root)
    else:
        root = out_dir / 'Geolife Trajectories 1.3' / 'Data'
    if not root.exists():
        raise SystemExit(f"GeoLife root not found: {root}")

    print(f"=== Preparing GeoLife ===")
    print(f"  root      : {root}")
    print(f"  n_target  : {args.n_target}")
    print(f"  length    : {args.min_len}..{args.max_len}")
    print(f"  gap (min) : {args.gap_min}")

    # Collect all .plt files
    plt_files = sorted(root.glob('*/Trajectory/*.plt'))
    print(f"  found {len(plt_files)} .plt files")

    random.seed(args.seed)
    np.random.seed(args.seed)

    bbox = BEIJING_BBOX

    all_trajs = []
    t0 = time.time()
    for plt in tqdm(plt_files, desc='parse'):
        pts = parse_plt(plt)
        if not pts:
            continue
        # Segment by gap
        for seg in segment_by_gap(pts, args.gap_min):
            # Filter by bbox
            seg = filter_bbox(seg, bbox)
            if args.min_len <= len(seg) <= args.max_len:
                all_trajs.append(seg)
    print(f"  segmented to {len(all_trajs)} sub-trajectories in {time.time()-t0:.1f}s")

    if len(all_trajs) < args.n_target:
        print(f"  ! only {len(all_trajs)} trajectories after filter; using all")
        n_pick = len(all_trajs)
    else:
        n_pick = args.n_target

    # Uniform sample
    idx = np.random.permutation(len(all_trajs))[:n_pick].tolist()
    sampled = [all_trajs[i] for i in idx]
    print(f"  sampled {len(sampled)} trajectories")

    # Compute geographic stats for meta.json
    all_lons = [p[0] for t in sampled for p in t]
    all_lats = [p[1] for t in sampled for p in t]
    lens = [len(t) for t in sampled]

    if not sampled:
        raise SystemExit('No eligible GeoLife trips; check --root and the requested length range.')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / 'trajs_10000.pkl'
    with open(out_pkl, 'xb') as f:
        pickle.dump(sampled, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  saved {out_pkl} ({out_pkl.stat().st_size/1e6:.1f} MB)")

    # Tight bbox + padding for QuadTree (1 % margin)
    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)
    pad_lon = (lon_max - lon_min) * 0.01
    pad_lat = (lat_max - lat_min) * 0.01
    x_range = [lon_min - pad_lon, lon_max + pad_lon]
    y_range = [lat_min - pad_lat, lat_max + pad_lat]

    meta = {
        "name": "GeoLife",
        "city": "Beijing, China",
        "source": "https://www.microsoft.com/en-us/download/details.aspx?id=52367",
        "subset": f"{n_pick} trajectories, segmented by {args.gap_min}-min gap, "
                  f"Beijing bbox, len {args.min_len}-{args.max_len}",
        "n_trajectories": n_pick,
        "split": {"train": [0, int(0.6*n_pick)], "val": [int(0.6*n_pick), n_pick]},
        "x_range": x_range,
        "y_range": y_range,
        "data_features": [
            float(np.mean(all_lons)), float(np.std(all_lons)),
            float(np.mean(all_lats)), float(np.std(all_lats)),
        ],
        "max_nodes": 50,
        "max_depth": 50,
        "sampling_interval_s": 5.0,
        "timestamps": "actual (parsed from .plt date+time)",
        "traj_pkl": "trajs_10000.pkl",
        "distances": {
            "hausdorff": {"path": "dis_hausdorff.pkl", "status": "pending"},
            "dtw":       {"path": "dis_dtw.pkl",       "status": "pending"},
        },
        "stats": {
            "len_min": int(min(lens)), "len_max": int(max(lens)),
            "len_mean": float(np.mean(lens)), "len_median": int(np.median(lens)),
        },
        "seed": args.seed,
    }
    with open(out_dir / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"  meta.json updated.")
    print(f"  bbox: lon=[{x_range[0]:.4f}, {x_range[1]:.4f}], lat=[{y_range[0]:.4f}, {y_range[1]:.4f}]")
    print(f"  len: min={meta['stats']['len_min']} max={meta['stats']['len_max']} mean={meta['stats']['len_mean']:.1f}")


if __name__ == '__main__':
    main()
