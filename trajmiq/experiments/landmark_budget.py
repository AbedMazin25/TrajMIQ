#!/usr/bin/env python3
"""Matched 10K landmark ranking. The compressed variants are OURS, not LB-TrajRep
methods or certified lower bounds. No archive, model, pivot fitting or reranking.

From the repository root: python -m trajmiq.experiments.landmark_budget --dataset porto \
    --out results/trajmiq_r3/landmark_budget_porto.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()
# Only the local adapter's protocol constants and ID-tied top-k; never call upstream().
from trajmiq.experiments.lbtrajrep import COMMIT, N, SEED, SOURCES, TRAIN, VAL, top
from trajmiq.core.preprocess import IsotropicNormalizer, load_raw_dataset
from trajmiq.training import load_gt_distance_matrix

ROOT = PROJECT / 'results' / 'trajmiq_r3'
MEASURES = ('hausdorff', 'dtw', 'frechet')  # Also the deterministic selection tie order.
COLUMNS = ('recall10', 'coverage50', 'coverage250', 'recall50')
DENOM = np.array([10, 10, 10, 50])
ITERATIONS = 50


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read_report(name, expected):
    source = ROOT / name
    if name.startswith('active_') and not source.is_file():
        source = PROJECT / 'results' / 'trajmiq_phasea' / name
    raw = source.read_bytes()
    report = json.loads(raw)
    for key, value in expected.items():
        check(report[key] == value, f'{name}: incompatible {key}')
    return report, dict(file=name, sha256=hashlib.sha256(raw).hexdigest())


@nb.njit(fastmath=False)
def encode(xy, offsets, pivots):
    """All raw FP32 points, no padding, subsampling, rescaling or epsilon."""
    phi = np.empty((len(offsets) - 1, len(pivots)), np.float32)
    for i in range(len(phi)):
        for j in range(len(pivots)):
            best = np.float32(np.inf)
            for k in range(offsets[i], offsets[i + 1]):
                dx = xy[k, 0] - pivots[j, 0]
                dy = xy[k, 1] - pivots[j, 1]
                best = min(best, dx * dx + dy * dy)
            phi[i, j] = np.sqrt(best)
    return phi


@dataclass
class Index:
    source: str
    pivots: np.ndarray
    phi: np.ndarray  # Full-precision query features, also the uncompressed gallery.
    ends: np.ndarray
    codes: np.ndarray | None = None
    books: np.ndarray | None = None

    def describe(self):
        raw = self.codes is None
        size = self.phi.nbytes + self.ends.nbytes if raw else self.codes.nbytes
        return dict(source=self.source, landmarks=len(self.pivots), endpoint_columns=self.ends.shape[1],
                    bytes_per_id=size // N, gallery_code_bytes=size, pivot_bytes=self.pivots.nbytes,
                    codebook_bytes=0 if raw else self.books.nbytes, pivots=self.pivots.tolist(),
                    pivots_sha256=digest(self.pivots), phi_sha256=digest(self.phi),
                    endpoints_sha256=digest(self.ends) if self.ends.size else None,
                    codes_sha256=None if raw else digest(self.codes),
                    books_sha256=None if raw else digest(self.books),
                    books=None if raw else self.books.tolist())


def load_sources(dataset):
    corpus = load_raw_dataset(PROJECT / 'data', dataset)
    check((N, TRAIN, VAL) == (10000, 6000, 7000) and len(corpus) == N and
          corpus.split == dict(train=(0, TRAIN), val=(TRAIN, VAL), test=(VAL, N)), 'Wrong split')
    preproc = IsotropicNormalizer.fit_on_train(corpus, (0, TRAIN)).preproc_hash  # Check only.
    active, info = read_report(f'active_{dataset}.json', dict(dataset=dataset, fitting=[0, TRAIN],
                               validation=[TRAIN, VAL], test=[VAL, N]))
    check(active['source']['preproc_hash'] == preproc, 'Active preprocessing mismatch')
    gt_hashes = {m: active['source']['gt_float32_sha256'][m] for m in MEASURES}
    xy, off = np.ascontiguousarray(corpus.flat_xyt[:, :2]), corpus.offsets
    check(xy.dtype == np.float32 and np.isfinite(xy).all() and off[0] == 0 and
          off[-1] == len(xy) and (np.diff(off) > 0).all(), 'Invalid raw points')
    ends = np.column_stack((xy[off[:-1]], xy[off[1:] - 1])).astype(np.float64)
    expected = dict(dataset=dataset, upstream=COMMIT, source_hashes={k: v[0] for k, v in SOURCES.items()},
                    train=[0, TRAIN], test=[VAL, N], gallery=[0, N], self_excluded=True, preproc_hash=preproc,
                    seed=SEED, anchors=512, hard_neighbors=50, sampled_per_anchor=5, candidates_per_step=512)
    provenance = dict(active=info, lb={}, protocol=expected, gt_float32_sha256=gt_hashes,
                      xy_sha256=digest(xy), offsets_sha256=digest(off))
    original, refs = {}, {}
    for m in MEASURES:
        ordered = m != 'hausdorff'
        ref, src = read_report(f'lb_{dataset}_{m}.json', dict(expected, metric=m,
                               variant='PSE' if ordered else 'PIVOT', pivot_bytes=256,
                               bytes_per_trip=160 if ordered else 128))
        p = np.asarray(ref['pivots'], np.float32)
        check(p.shape == (32, 2) and np.array_equal(p, ref['pivots']) and
              np.isin(p.view(np.uint64), xy[:off[TRAIN]].view(np.uint64)).all(),
              f'{m}: expected ordered FP32 pivots drawn from training points')
        phi = encode(xy, off, p)
        check(np.isfinite(phi).all(), f'{m}: invalid landmark minima')
        original[m] = Index(m, p, phi, ends.copy() if ordered else ends[:, :0])
        refs[m] = ref
        provenance['lb'][m] = dict(src, variant=ref['variant'], pool_size=ref['pool_size'])
    return original, ends, refs, provenance


def truth_for_split(dataset, hashes, start, stop):
    # One matrix at a time; don't even extract test neighborhoods until selection is frozen.
    truth = {}
    for m in MEASURES:
        gt = load_gt_distance_matrix(dataset, m, PROJECT / 'data')
        check(gt.shape == (N, N) and gt.dtype == np.float32 and digest(gt) == hashes[m],
              f'{m}: FP32 GT differs from active study')
        ids = np.empty((stop - start, 50), np.int64)
        for i, q in enumerate(range(start, stop)):
            row = gt[q, :stop].copy()
            row[q] = 0
            check(np.isfinite(row).all() and row.min() >= 0, f'{m}: invalid GT at {q}')
            ids[i] = top(row, q, 50)
        truth[m] = ids
        del gt
    return truth


def nearest(x, centers):
    # FP64 midpoints avoid loss of precision on raw longitude. Lower code wins a tie.
    c = centers.astype(np.float64, copy=False)
    return np.searchsorted((c[:-1] + c[1:]) * 0.5, x, side='left')


def fit_scalar(train):
    """Deterministic one-dimensional Lloyd quantizer; no random or test inputs."""
    check(train.shape == (TRAIN,), 'Quantizer fitting must use the training split only')
    x = np.sort(train.astype(np.float64))
    c = np.quantile(x, np.linspace(0, 1, 256))
    for _ in range(ITERATIONS):
        labels = nearest(x, c)
        count = np.bincount(labels, minlength=256)
        total = np.bincount(labels, weights=x, minlength=256)
        updated = np.divide(total, count, out=c.copy(), where=count > 0)
        updated.sort()
        if np.array_equal(updated, c):
            break
        c = updated
    return c.astype(np.float32)


def compact(base, ends, width):
    phi = np.ascontiguousarray(base.phi[:, :width])
    endpoint = ends if width == 12 else ends[:, :0]
    x = np.column_stack((phi, endpoint))
    books = np.stack([fit_scalar(col[:TRAIN]) for col in x.T])
    codes = np.empty((N, 16), np.uint8)
    for j, book in enumerate(books):
        codes[:, j] = nearest(x[:, j], book)
    check(books.shape == (16, 256) and np.isfinite(books).all() and codes.nbytes == N * 16,
          'Invalid scalar quantization layout')
    return Index(base.source, base.pivots[:width], phi, endpoint, codes, books)


@nb.njit(fastmath=False)
def scan(phi, ends, codes, books, ordered, first, last, stop):
    """FP32 L-infinity score; max with FP64 endpoint L2 norms cast to FP32 for PSE."""
    scores = np.empty((last - first, stop), np.float32)
    d = phi.shape[1]
    for q in range(first, last):
        for i in range(stop):
            cost = np.float32(0)
            for j in range(d):
                # Only the gallery is compressed. Never read a compact gallery's raw features.
                value = phi[i, j] if codes is None else books[j, codes[i, j]]
                cost = max(cost, abs(phi[q, j] - value))
            if ordered:
                for j in (0, 2):
                    if codes is None:
                        x, y = ends[i, j], ends[i, j + 1]
                    else:
                        x = np.float64(books[d + j, codes[i, d + j]])
                        y = np.float64(books[d + j + 1, codes[i, d + j + 1]])
                    dx, dy = ends[q, j] - x, ends[q, j + 1] - y
                    cost = max(cost, np.float32(np.sqrt(dx * dx + dy * dy)))
            scores[q - first, i] = cost
    return scores


def hits(pred, truth):
    ten = set(truth[:10])
    counts = [len(ten.intersection(pred[:k])) for k in (10, 50, 250)]
    return np.array(counts + [len(set(truth).intersection(pred[:50]))]) / DENOM


def audit_row(q, scores, pred, truth, row, ref, tol, changes):
    """Saved IDs exist only for top 10. For deeper cutoffs require a plausible GT boundary swap."""
    old = np.asarray(ref['top10'][q - VAL])
    saved = np.asarray(ref['per_query'][q - VAL])
    if np.array_equal(pred[:10], old) and np.array_equal(row, saved):
        return
    check(len(changes) < 3 and len(set(old)) == 10 and old.min() >= 0 and old.max() < N and
          q not in old and saved[0] == len(set(old).intersection(truth[:10])) / 10,
          f'{q}: invalid or excessive original mismatches')
    gap = float(np.max(np.abs(scores[old] - scores[pred[:10]])))
    delta = np.rint((saved - row) * DENOM).astype(int)
    check(gap <= tol and np.max(np.abs(delta)) <= 1, f'{q}: unbounded ranking change {gap}, {delta}')
    margins = {}
    for col, k in ((1, 50), (2, 250), (3, 50)):
        if delta[col]:
            ids = truth[:DENOM[col]]
            inside = delta[col] < 0
            candidates = ids[np.isin(ids, pred[:k]) == inside]
            # An included GT item can only fall out if the first excluded score is close.
            boundary = np.partition(scores, k)[k] if inside else scores[pred[k - 1]]
            margin = float(np.min(np.abs(scores[candidates] - boundary), initial=np.inf))
            check(margin <= tol, f'{q}: no near-tied GT item at cutoff {k}')
            margins[COLUMNS[col]] = margin
    changes.append(dict(qid=q, saved=saved.tolist(), reproduced=row.tolist(), saved_top10=old.tolist(),
                        reproduced_top10=pred[:10].tolist(), max_rank_gap=gap, cutoff_gaps=margins))


def evaluate(index, m, truth, start, ref=None):
    stop = start + len(truth)
    ordered = m != 'hausdorff'
    check(not ordered or index.ends.shape[1] == 4, 'Missing ordered endpoints')
    rows = np.empty((len(truth), 4))
    changes = []
    # Two rounded minima per difference; compare two such differences at the largest phi scale.
    tol = 4 * float(np.spacing(index.phi.max())) if ref is not None else None
    for lo in range(start, stop, 32):
        block = scan(index.phi, index.ends, index.codes, index.books, ordered, lo, min(lo + 32, stop), stop)
        check(np.isfinite(block).all(), f'{m}: nonfinite scores')
        for q, scores in enumerate(block, lo):
            i = q - start
            pred = top(scores, q)
            rows[i] = hits(pred, truth[i])
            if ref is not None:
                audit_row(q, scores, pred, truth[i], rows[i], ref, tol, changes)
    if ref is None:
        return rows, None
    saved = np.asarray(ref['per_query'])
    check(saved.shape == rows.shape and np.shape(ref['top10']) == (len(rows), 10) and
          np.array_equal(saved, np.rint(saved * DENOM) / DENOM) and
          np.allclose(saved.mean(0), [ref['metrics'][k] for k in COLUMNS], rtol=0, atol=1e-12),
          f'{m}: inconsistent original report')
    audit = dict(exact=not changes, checked_queries=len(rows), score_gap_limit=tol, changes=changes,
                 reproduced_means=rows.mean(0).tolist(), mean_delta=(rows - saved).mean(0).tolist())
    print(m, 'original checked:', len(changes), 'near-tie differences', flush=True)
    return saved, audit  # Preserve the published adapter rows even in the near-tie case.


def summarize(rows):
    return {m: x.mean(0).tolist() for m, x in rows.items()}


def select_shared(candidates, truth):
    trials, validation = {}, {}
    for source, idx in candidates.items():
        rows = {m: evaluate(idx, m, truth[m], TRAIN)[0] for m in MEASURES}
        validation[source] = rows
        count = sum(int(np.rint(x[:, 0] * 10).sum()) for x in rows.values())
        trials[source] = dict(metrics=summarize(rows), hits10=count,
                              macro_recall10=count / (10 * (VAL - TRAIN) * len(MEASURES)))
    winner = max(MEASURES, key=lambda m: trials[m]['hits10'])
    selection = dict(candidates=trials, selected_source=winner, tie_order=MEASURES,
                     criterion='Maximize validation macro recall10; compare integer hit totals only.')
    return winner, validation[winner], selection


def run(dataset):
    original, ends, refs, provenance = load_sources(dataset)
    dedicated = {m: compact(original[m], ends, 16 if m == 'hausdorff' else 12) for m in MEASURES}
    candidates = dict(dedicated, hausdorff=compact(original['hausdorff'], ends, 12))
    hashes = provenance['gt_float32_sha256']
    val = truth_for_split(dataset, hashes, TRAIN, VAL)
    winner, shared_val, selection = select_shared(candidates, val)
    print(dataset, 'frozen shared pivot source:', winner, flush=True)
    test = truth_for_split(dataset, hashes, VAL, N)
    runs, reproduction = {}, {}
    for name, indexes in [('original_32', original), ('ours_dedicated_16', dedicated),
                          ('ours_shared_16', {'shared': candidates[winner]})]:
        layout = {k: idx.describe() for k, idx in indexes.items()}
        storage = {k: sum(item[k] for item in layout.values()) for k in
                   ('bytes_per_id', 'gallery_code_bytes', 'codebook_bytes', 'pivot_bytes')}
        storage['total_bytes'] = sum(storage[k] for k in ('gallery_code_bytes', 'codebook_bytes', 'pivot_bytes'))
        validation, testing = {}, {}
        for m in MEASURES:
            if 'shared' in indexes:
                idx, validation[m] = indexes['shared'], shared_val[m]
            else:
                idx = indexes[m]
                validation[m] = evaluate(idx, m, val[m], TRAIN)[0]
            ref = refs[m] if name == 'original_32' else None
            testing[m], audit = evaluate(idx, m, test[m], VAL, ref)
            if audit is not None:
                reproduction[m] = audit
        result = dict(indexes=layout, storage=storage)
        for split, rows in [('validation', validation), ('test', testing)]:
            result[split] = dict(metrics=summarize(rows), macro=np.stack(list(rows.values())).mean((0, 1)).tolist(),
                                 per_query={m: x.tolist() for m, x in rows.items()})
        runs[name] = result
        print(name, 'test macro:', result['test']['macro'], flush=True)
    return dict(dataset=dataset, measures=MEASURES, score_columns=COLUMNS, fitting=[0, TRAIN],
                validation=[TRAIN, VAL], test=[VAL, N], provenance=provenance, shared_selection=selection,
                scope='OUR compressed ranking variants, NOT certified bounds or upstream methods. No ERP.',
                protocol='Ascending ID rows, half-open splits, gallery [0, split end) excluding self; '
                         'FP32 scores and GT, ties by ID. Fractions of GT top 10 at 10/50/250, then GT top 50 at 50. '
                         'Raw FP32 landmark minima, FP64 endpoints (start x,y,end x,y), uncompressed queries. '
                         'PIVOT for Hausdorff ignores endpoints; PSE for DTW and Frechet.',
                quantizer=dict(bits=8, max_iterations=ITERATIONS, fitting=[0, TRAIN],
                               method='Independent sorted 1D Lloyd; linear quantiles 0:1/255:1, FP64 updates, '
                                      'retain empty centers, FP32 books, nearest by FP64 midpoint (ties left).'),
                accounting='Standalone records counted once per index, not per consumer. Books and pivots separate; '
                           'excludes IDs, metadata, raw/query data and scratch. SHA256 of contiguous array bytes.',
                reproduction_policy='Original saved test rows retained. Check all ordered top10 IDs and four scores. '
                                    'At most 3 changed queries per measure, <=1 hit per column per changed row, '
                                    'within 4 FP32 ULPs at maximum landmark scale. Deeper IDs not saved: require '
                                    'a compatible GT item at the boundary. Near ties consistent with rounding, not proof.',
                reproduction=reproduction, runs=runs, numpy=np.__version__, numba=nb.__version__,
                torch=str(torch.__version__), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('porto', 'tdrive', 'geolife'), required=True)
    parser.add_argument('--out', type=Path, required=True, help='New JSON file')
    args = parser.parse_args()
    if os.path.lexists(args.out):
        parser.error('Refusing to overwrite results')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = run(args.dataset)
    payload = json.dumps(report, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        f.write(payload + '\n')
    print('LANDMARK BUDGET COMPLETE', args.out, flush=True)


if __name__ == '__main__':
    main()
