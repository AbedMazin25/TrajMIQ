#!/usr/bin/env python3
"""Active-only specialist PQ and OPQ on the frozen 10K, six-layer shared model.

From the repository root: python -m trajmiq.experiments.active_budget --dataset porto \
    --out results/trajmiq_phasea/active_porto.json

Requires opq_{dataset}.json for provenance. Its sibling NPZ supplies matched
query rows; without it, reproduce plain shared for the primary comparisons.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

import faiss
import numpy as np
import torch

from trajmiq.experiments.budget_opq import coverage, rotated
from trajmiq.experiments.equal_budget import (
    BOOT, D, K, METRIC_NAMES, N, SPLITS, TRAIN, VAL, digest, fit_pq, load_gt_distance_matrix,
    load_joint, lookup_select, true_neighbors,
)
from trajmiq.core.head import MeasureGateBank

BUDGETS = (16, 32, 64)
ACTIVE = {'hausdorff': 80, 'dtw': 127, 'frechet': 120, 'erp': 128}
COLUMNS = ['scan', 'coverage50', 'coverage250']
CONTROLS = ('plain', 'rms', 'separate', 'opq')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_model(source, weights):
    ck = torch.load(source['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    check(ck['n_layers'] == 6 and ck['coord_only'], 'Expected six-layer CoordOnly shared checkpoint')
    bank = MeasureGateBank(d_sub=8, coord_only=True, v3_mode=True)
    check(set(METRIC_NAMES) == set(ACTIVE) and (D, TRAIN, VAL, N) == (128, 6000, 7000, 10000),
          'Unexpected 10K protocol')
    for metric, count in ACTIVE.items():
        mask = bank.get_channel_mask(metric).numpy().ravel().astype(bool)
        check(mask.sum() == count and np.array_equal(weights[metric] > 0, mask),
              f'Wrong structural support for {metric}')


def train_pq(x, m, seed):
    """The equal-budget IndexPQ recipe, also for widths other than 128."""
    d = x.shape[1]
    if d == D:
        return fit_pq(x, m, seed)
    x = np.ascontiguousarray(x, dtype=np.float32)
    index = faiss.IndexPQ(d, m, 8)
    cp = index.pq.cp
    cp.seed, cp.niter, cp.nredo, cp.min_points_per_centroid = seed, 25, 1, 1
    index.pq.cp = cp
    index.train(x[:TRAIN])
    book = faiss.vector_to_array(index.pq.centroids).reshape(m, 256, d // m)
    return index.sa_encode(x), book


def rotate(x, m, seed):
    """budget_opq.rotated fixes D=128; use its recipe at smaller D too."""
    d = x.shape[1]
    if d == D:
        return rotated(x, m, seed)
    rot = faiss.OPQMatrix(d, m)
    rot.niter = 20
    inner = faiss.ProductQuantizer(d, m, 8)
    inner.cp.min_points_per_centroid = 1
    inner.cp.seed = seed
    rot.pq = inner
    rot.train(x[:TRAIN])
    z = np.ascontiguousarray(rot.apply_py(x), dtype=np.float32)
    check(np.isfinite(z).all() and np.allclose(np.linalg.norm(x, axis=1), np.linalg.norm(z, axis=1),
                                               rtol=1e-4, atol=1e-5), 'OPQ changed norms')
    return z


def fit_active(phi, m, seed, opq):
    groups = np.array_split(phi, m, axis=1)
    widths = [g.shape[1] for g in groups]
    check(min(widths) > 0 and all(g[:TRAIN].any() for g in groups), 'Empty input subspace')
    if opq:
        # Distribute the minimum padding across short groups. Appending all
        # eight zeros at the end of Frechet-120 at M=16 would leave a dead block.
        pad = [max(widths) - w for w in widths]
        check(sum(pad) == (-phi.shape[1]) % m, 'Nonminimal padding')
        padded = np.concatenate([np.pad(g, ((0, 0), (0, p))) for g, p in zip(groups, pad)], axis=1)
        z = rotate(np.ascontiguousarray(padded), m, seed)
        codes, books = train_pq(z, m, seed)
    else:
        pad = [0] * m
        z = phi
        parts = [train_pq(g, 1, seed) for g in groups]
        codes = np.concatenate([c for c, _ in parts], axis=1)
        books = [book[0] for _, book in parts]
    check(codes.shape == (N, m) and codes.dtype == np.uint8 and codes.nbytes == N * m,
          'Expected one byte per subquantizer')
    used = [len(np.unique(codes[:TRAIN, i])) for i in range(m)]
    check(min(used) > 1, 'Unused training code column')
    check(len(books) == m and all(book.shape == (256, w + p) and book.dtype == np.float32
                                  and np.isfinite(book).all() for book, w, p in zip(books, widths, pad)),
          'Invalid active codebook')
    layout = dict(input_widths=widths, zero_padding=pad, indexed_dim=z.shape[1],
                  distinct_train_codes=used, code_bytes=codes.nbytes)
    return z, codes, books, layout


def score(z, codes, books, first, end, truth):
    if z.shape[1] == D:
        return coverage(z, np.asarray(books), codes, first, end, truth)
    # Same FP32 LUT and sorted, self-excluding ADC kernel, with ragged widths.
    groups = np.array_split(z, len(books), axis=1)
    scores = []
    for lo in range(first, end, 64):
        hi = min(lo + 64, end)
        lut = np.empty((hi - lo, len(books), 256), dtype=np.float32)
        for j, (g, book) in enumerate(zip(groups, books)):
            lut[:, j] = np.sum((g[lo:hi, None, :] - book[None]) ** 2, axis=-1, dtype=np.float32)
        check(np.isfinite(lut).all() and lut.max() < np.finfo(np.float32).max / len(books), 'Unsafe LUT')
        ids = lookup_select(codes[:end], lut, lo, 250)
        hits = (ids[:, :, None] == truth[lo-first:hi-first, None, :]).any(axis=2)
        scores.append(np.column_stack([hits[:, :k].sum(1) / K for k in (K, 50, 250)]))
    return np.concatenate(scores)


def storage(b, dims, opq):
    codes = N * b
    books = sum(dims) * 256 * 4
    rotations = sum(d * d for d in dims) * 4 if opq else 0
    return dict(index_dims=dims, bytes_per_index_per_id=b // len(dims), gallery_code_bytes=codes,
                codebook_bytes=books, rotation_bytes=rotations, total_bytes=codes + books + rotations)


def load_controls(report, arrays):
    path = Path('results/trajmiq_phasea') / f"opq_{report['dataset']}.json"
    ref = json.loads(path.read_text(encoding='utf-8'))
    for key in ('dataset', 'seed', 'faiss', 'measures', 'score_columns', 'opq_iterations',
                'fitting', 'validation', 'test'):
        check(ref[key] == report[key], f'{path}: incompatible {key}')
    for key in ('run_id', 'epoch', 'coord_only', 'stage1_ckpt_hash', 'preproc_hash', 'psi_sha256', 'weights'):
        check(ref['source'][key] == report['source'][key], f'{path}: incompatible source.{key}')
    npz = path.with_suffix('.npz')
    report['reference'] = dict(json=str(path), npz=str(npz) if npz.is_file() else None)
    for b in BUDGETS:
        for name in CONTROLS:
            key = f'{name}_{b}'
            row = ref['runs'][key]
            count = 1 if name in ('plain', 'rms') else 4
            check(row['indexes'] == count and row['bytes'] == b, f'Wrong budget for {key}')
            row['storage'] = storage(b, [D] * count, name == 'opq')
            report['runs'][key] = row
            for split in SPLITS:
                means = np.array([row['metrics'][metric][split] for metric in METRIC_NAMES])
                check(means.shape == (4, 3) and np.all((0 <= means) & (means <= 1)) and
                      np.allclose(means.mean(0), row[split]['macro'], rtol=0, atol=1e-10),
                      f'Invalid reference means: {key} {split}')
    if not npz.is_file():
        return
    with np.load(npz, allow_pickle=False) as raw:
        for key, row in report['runs'].items():
            for split, (start, stop) in SPLITS.items():
                values = []
                for metric in METRIC_NAMES:
                    name = f'{key}_{metric}_{split}'
                    x = raw[name]
                    check(x.shape == (stop - start, 3) and np.all((0 <= x) & (x <= 1)) and
                          np.all(np.diff(x, axis=1) >= 0) and
                          np.allclose(x.mean(0), row['metrics'][metric][split], rtol=0, atol=1e-10),
                          f'Unmatched reference rows: {name}')
                    arrays[name] = x
                    values.append(x)
                macro = np.mean(values, axis=0)
                check(np.array_equal(macro, raw[f'{key}_{split}']), f'Unmatched macro: {key} {split}')
                arrays[f'{key}_{split}'] = macro


def paired(runs, arrays, split, seed):
    # Each bootstrap draw uses the same query multiplicities across all arms,
    # budgets, measures and score columns. Macro is formed before resampling.
    columns, deltas = [], []
    for key, row in runs.items():
        base = f"plain_{row['bytes']}"
        if key == base or f'{key}_{split}' not in arrays:
            continue
        for metric in (*METRIC_NAMES, 'macro'):
            suffix = f'_{split}' if metric == 'macro' else f'_{metric}_{split}'
            columns.append((key, metric))
            deltas.append(arrays[base + suffix] - arrays[key + suffix])
    diff = np.column_stack(deltas)
    n = len(diff)
    rng = np.random.default_rng(seed)
    draws = np.empty((BOOT, diff.shape[1]))
    for lo in range(0, BOOT, 100):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=min(100, BOOT - lo))
        draws[lo:lo+len(counts)] = counts @ diff / n
    means = diff.mean(0).reshape(-1, 3)
    ci = np.percentile(draws, [2.5, 97.5], axis=0).reshape(2, -1, 3)
    out = {}
    for i, (key, metric) in enumerate(columns):
        out.setdefault(key, {})[metric] = dict(mean=means[i].tolist(), ci95=ci[:, i].tolist())
    return out


def run(dataset, seed):
    psi, weights, source = load_joint(dataset, seed)
    check_model(source, weights)
    runs, arrays = {}, {}
    report = dict(dataset=dataset, seed=seed, source=source, n_layers=6, active=ACTIVE,
                  faiss=faiss.__version__, measures=list(METRIC_NAMES), score_columns=COLUMNS,
                  fitting=[0, TRAIN], validation=[TRAIN, VAL], test=[VAL, N], opq_iterations=20,
                  pq=dict(bits=8, niter=25, nredo=1, min_points_per_centroid=1, seed=seed),
                  protocol='Frozen w*Psi, no additional clipping. Half-open ID splits; gallery [0,split end) '
                           'excluding self. FP32 ADC, ties by ID; fractions of GT top 10; equal-measure macro.',
                  budget='Total code bytes per trajectory. Storage at 10K includes FP32 books and dense OPQ '
                         'matrices; excludes gates/scales, IDs, metadata, encoder, raw data and working memory.',
                  bootstrap=dict(replicates=BOOT, seed=seed, contrast='plain shared minus named arm at equal bytes',
                                 primary=['active_pq', 'active_opq'],
                                 method='Paired query-ID percentile 95% [lower,upper] in score_columns order; '
                                        'pointwise conditional on frozen model, gallery and fits; no seed variation.'),
                  runs=runs)
    load_controls(report, arrays)
    # JSON has no query IDs. If the rows are missing, never bootstrap averages:
    # refit just plain shared, then check every split/measure against the JSON.
    plain = {} if arrays else {b: fit_pq(psi, b, seed) for b in BUDGETS}
    source['gt_float32_sha256'] = {}
    for metric in METRIC_NAMES:
        gt = load_gt_distance_matrix(dataset, metric, Path('data'))
        check(gt.shape == (N, N), f'Invalid GT shape for {metric}')
        source['gt_float32_sha256'][metric] = digest(gt)
        truth = {s: true_neighbors(gt, *bounds) for s, bounds in SPLITS.items()}
        del gt
        w = weights[metric]
        phi = np.ascontiguousarray(psi * w)
        active = np.ascontiguousarray(phi[:, w > 0])
        for b in BUDGETS:
            if b in plain:
                codes, book = plain[b]
                weighted = book * w.reshape(b, 1, D // b)
                for split, bounds in SPLITS.items():
                    x = coverage(phi, weighted, codes, *bounds, truth[split])
                    expected = runs[f'plain_{b}']['metrics'][metric][split]
                    check(np.allclose(x.mean(0), expected, rtol=0, atol=1e-10), 'Plain reproduction mismatch')
                    arrays[f'plain_{b}_{metric}_{split}'] = x
            for name in ('active_pq', 'active_opq'):
                key = f'{name}_{b}'
                row = runs.setdefault(key, dict(bytes=b, indexes=4, metrics={}, layout={}))
                z, codes, books, layout = fit_active(active, b // 4, seed, name == 'active_opq')
                row['layout'][metric] = layout
                row['metrics'][metric] = {}
                for split, bounds in SPLITS.items():
                    x = score(z, codes, books, *bounds, truth[split])
                    arrays[f'{key}_{metric}_{split}'] = x
                    row['metrics'][metric][split] = x.mean(0).tolist()
                print(dataset, key, metric, row['metrics'][metric], flush=True)
    for key, row in runs.items():
        if key.startswith('active_'):
            layout = row['layout']
            check(len(layout) == 4 and sum(v['code_bytes'] for v in layout.values()) == N * row['bytes'],
                  f'Wrong total code bytes for {key}')
            dims = [layout[m]['indexed_dim'] for m in METRIC_NAMES]
            row['storage'] = storage(row['bytes'], dims, key.startswith('active_opq_'))
        if key.startswith('active_') or (plain and key.startswith('plain_')):
            for split in SPLITS:
                x = np.stack([arrays[f'{key}_{m}_{split}'] for m in METRIC_NAMES])
                arrays[f'{key}_{split}'] = x.mean(0)
                row[split] = dict(macro=x.mean((0, 1)).tolist(), worst=x.mean(1).min(0).tolist())
        print(dataset, key, 'test macro', row['test_vs_all']['macro'], flush=True)
    report['paired'] = {s: paired(runs, arrays, s, seed) for s in SPLITS}
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('porto', 'tdrive', 'geolife'))
    parser.add_argument('--out', required=True, type=Path, help='New JSON path; also writes sibling NPZ')
    parser.add_argument('--seed', type=int, default=2021)
    args = parser.parse_args()
    npz = args.out.with_suffix('.npz')
    if args.out == npz or any(os.path.lexists(p) for p in (args.out, npz)):
        parser.error('Provide unused, distinct JSON and NPZ paths')
    if not 0 <= args.seed < 2**31:
        parser.error('Expected a nonnegative signed 32-bit seed')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(1)
    report, arrays = run(args.dataset, args.seed)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with npz.open('xb') as f:
        np.savez_compressed(f, **arrays)
    with args.out.open('x', encoding='utf-8') as f:
        f.write(payload + '\n')
    print('ACTIVE BUDGET COMPLETE', args.out, npz, flush=True)


if __name__ == '__main__':
    main()
