#!/usr/bin/env python3
"""Rebuild the paper's ordered Porto-10K collection from the public UCI file (dataset 339, CC BY 4.0).

    python -m trajmiq.experiments.prepare_porto_10k --archive porto.zip --out-dir data/porto

--archive accepts the UCI zip, train.csv.zip or train.csv. The ID file lists 10,000 TRIP_IDs in the paper's order.
Trips are copied unmodified. Expected preprocessing ID after loading with TrajMIQ: 5827728f4d1fa32f.
"""
import argparse, csv, io, json, pickle, zipfile
from pathlib import Path
import numpy as np


def open_csv(path):
    if path.suffix != '.zip':
        return open(path, newline='', encoding='utf-8')
    z = zipfile.ZipFile(path)
    names = z.namelist()
    inner = next((n for n in names if n.endswith('train.csv')), None)
    if inner is None:
        nested = next(n for n in names if n.endswith('train.csv.zip'))
        z = zipfile.ZipFile(io.BytesIO(z.read(nested)))
        inner = next(n for n in z.namelist() if n.endswith('train.csv'))
    return io.TextIOWrapper(z.open(inner), encoding='utf-8', newline='')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--ids', type=Path, default=Path(__file__).with_name('porto_10k_trip_ids.txt'))
    ap.add_argument('--out-dir', type=Path, default=Path('data/porto'))
    args = ap.parse_args()
    ids = args.ids.read_text().split()
    if len(ids) != 10000 or len(set(ids)) != 10000:
        raise SystemExit('Expected 10,000 distinct trip IDs')
    want = {t: i for i, t in enumerate(ids)}
    trips = [None] * len(ids)
    csv.field_size_limit(10 ** 9)
    with open_csv(args.archive) as f:
        for row in csv.DictReader(f):
            i = want.get(row['TRIP_ID'])
            # A few TRIP_IDs occur twice in the UCI file. The paper's trips all have more than 100 points.
            if i is not None and row['POLYLINE'].count('[') > 101:
                if trips[i] is not None:
                    raise SystemExit('Ambiguous trip ID ' + row['TRIP_ID'])
                trips[i] = np.asarray(json.loads(row['POLYLINE']), dtype=np.float64)
    missing = sum(t is None for t in trips)
    if missing:
        raise SystemExit(f'{missing} trips not found in the archive')
    if not all(t.ndim == 2 and t.shape[1] == 2 and np.isfinite(t).all() and 101 <= len(t) <= 888 for t in trips):
        raise ValueError('Invalid or unexpected coordinates in selected trips')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / 'trajs_10000.pkl', 'xb') as f:
        pickle.dump(trips, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {'name': 'Porto-10K', 'source': 'UCI Machine Learning Repository, dataset 339 (CC BY 4.0)', 'n_trajectories': 10000,
            'traj_pkl': 'trajs_10000.pkl', 'sampling_interval_s': 15.0, 'distances': {}}
    with open(args.out_dir / 'meta.json', 'x') as f:
        json.dump(meta, f, indent=2)
    n = np.array([len(t) for t in trips])
    print(f'Wrote 10,000 trips with {n.min()}-{n.max()} points, median {np.median(n):.0f}, {100 * (n > 256).mean():.1f}% above 256')


if __name__ == '__main__':
    main()
