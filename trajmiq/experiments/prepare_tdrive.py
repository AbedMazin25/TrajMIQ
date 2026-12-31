#!/usr/bin/env python
"""
Prepare T-Drive dataset → data/tdrive/trajs_10000.pkl + meta.json.

Input:  data/tdrive/release/taxi_log_2008_by_id/*.txt
        Each file:  taxi_id,YYYY-MM-DD HH:MM:SS,lon,lat

Pipeline (matches T-JEPA process_bj):
  1. Read each per-taxi .txt
  2. Sort by time (defensive)
  3. Segment by 10-min time gaps -> sub-trajectories
  4. Filter Beijing bbox (lon 115.7..117.4, lat 39.4..41.6)
  5. Filter length: 20 <= len <= 500
  6. Sample 10K uniformly
  7. Save as List[List[(lon, lat, unix_t)]] + meta.json

Usage:
    python -m trajmiq.experiments.prepare_tdrive
"""

import argparse
import csv
import json
import pickle
import random
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
V3_ROOT  = Path.cwd()

BEIJING_BBOX = {
    'min_lon': 115.7, 'max_lon': 117.4,
    'min_lat': 39.4,  'max_lat': 41.6,
}


def parse_taxi_txt(path):
    """Parse one taxi log; return list of (lon, lat, unix_t) sorted by time."""
    pts = []
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) < 4:
                continue
            try:
                dt = datetime.strptime(parts[1], '%Y-%m-%d %H:%M:%S')
                t = dt.replace(tzinfo=timezone.utc).timestamp()
                lon = float(parts[2])
                lat = float(parts[3])
                pts.append((lon, lat, t))
            except (ValueError, IndexError):
                continue
    pts.sort(key=lambda p: p[2])
    return pts


def segment_by_gap(points, gap_minutes=10):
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
    return [p for p in traj
            if bbox['min_lon'] < p[0] < bbox['max_lon']
            and bbox['min_lat'] < p[1] < bbox['max_lat']]


def dedup_consecutive(traj):
    """Drop consecutive duplicate (lon, lat) — common in T-Drive (parked taxis)."""
    if not traj:
        return traj
    out = [traj[0]]
    for p in traj[1:]:
        if abs(p[0] - out[-1][0]) > 1e-6 or abs(p[1] - out[-1][1]) > 1e-6:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None,
                    help="Folder containing taxi_log_2008_by_id/*.txt. "
                         "Default: data/tdrive/release/taxi_log_2008_by_id/")
    ap.add_argument('--n_target', type=int, default=10000)
    ap.add_argument('--min_len',  type=int, default=20)
    ap.add_argument('--max_len',  type=int, default=500)
    ap.add_argument('--gap_min',  type=int, default=10)
    ap.add_argument('--seed',     type=int, default=2021)
    args = ap.parse_args()

    out_dir = V3_ROOT / 'data' / 'tdrive'
    if args.root:
        root = Path(args.root)
    else:
        root = out_dir / 'release' / 'taxi_log_2008_by_id'
    if not root.exists():
        raise SystemExit(f"T-Drive root not found: {root}")

    print(f"=== Preparing T-Drive ===")
    print(f"  root      : {root}")
    print(f"  n_target  : {args.n_target}")
    print(f"  length    : {args.min_len}..{args.max_len}")
    print(f"  gap (min) : {args.gap_min}")

    txt_files = sorted(root.glob('*.txt'))
    print(f"  found {len(txt_files)} taxi files")

    random.seed(args.seed)
    np.random.seed(args.seed)

    all_trajs = []
    t0 = time.time()
    for txt in tqdm(txt_files, desc='parse'):
        pts = parse_taxi_txt(txt)
        if not pts:
            continue
        for seg in segment_by_gap(pts, args.gap_min):
            seg = filter_bbox(seg, BEIJING_BBOX)
            seg = dedup_consecutive(seg)
            if args.min_len <= len(seg) <= args.max_len:
                all_trajs.append(seg)
    print(f"  segmented to {len(all_trajs)} sub-trajectories in {time.time()-t0:.1f}s")

    n_pick = min(args.n_target, len(all_trajs))
    idx = np.random.permutation(len(all_trajs))[:n_pick].tolist()
    sampled = [all_trajs[i] for i in idx]
    print(f"  sampled {len(sampled)} trajectories")

    if not sampled:
        raise SystemExit('No eligible T-Drive trips; check --root and the requested length range.')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / 'trajs_10000.pkl'
    with open(out_pkl, 'xb') as f:
        pickle.dump(sampled, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  saved {out_pkl} ({out_pkl.stat().st_size/1e6:.1f} MB)")

    all_lons = [p[0] for t in sampled for p in t]
    all_lats = [p[1] for t in sampled for p in t]
    lens = [len(t) for t in sampled]

    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)
    pad_lon = (lon_max - lon_min) * 0.01
    pad_lat = (lat_max - lat_min) * 0.01
    x_range = [lon_min - pad_lon, lon_max + pad_lon]
    y_range = [lat_min - pad_lat, lat_max + pad_lat]

    meta = {
        "name": "T-Drive",
        "city": "Beijing, China",
        "source": "Microsoft Research T-Drive (Feb 2-8 2008, 10,357 taxis)",
        "subset": f"{n_pick} trajectories segmented by {args.gap_min}-min gap, "
                  f"Beijing bbox, len {args.min_len}-{args.max_len}, dedup consecutive",
        "n_trajectories": n_pick,
        "split": {"train": [0, int(0.6*n_pick)], "val": [int(0.6*n_pick), n_pick]},
        "x_range": x_range, "y_range": y_range,
        "data_features": [
            float(np.mean(all_lons)), float(np.std(all_lons)),
            float(np.mean(all_lats)), float(np.std(all_lats)),
        ],
        "max_nodes": 50, "max_depth": 50,
        "sampling_interval_s": 177.0,
        "timestamps": "actual (parsed from raw .txt)",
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
