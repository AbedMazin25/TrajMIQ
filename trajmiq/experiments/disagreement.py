#!/usr/bin/env python3
"""Held-out DTW vs discrete Frechet top-ten overlap, using frozen 10K results.

From the repository root: python -m trajmiq.experiments.disagreement --dataset porto \
    --out results/trajmiq_r4/disagreement_porto.json

No checkpoint, fitting or selection. Only the two exact GT matrices are scanned.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

PROJECT = Path.cwd()
TRAIN, VAL, N, K = 6000, 7000, 10000, 10
MEASURES = ('dtw', 'frechet')
COLUMNS = ['recall10', 'coverage50', 'coverage250']
LANDMARK = 'ours_shared_16'
BINS = ((0, 2), (3, 5), (6, 8), (9, 10))
BOOT, SEED = 10000, 2021

# Neither writer stores query IDs. Pin the original CPU rows, not just means
# (which cannot detect permutations). C-order uint8 hit counts [3000, 2, 3],
# ascending query ID, then MEASURES, then COLUMNS. Each arm stands alone so a
# missing secondary NPZ arm never requires a refit or a substitute.
ORDERED_HITS_SHA256 = {
    'porto': {
        'plain_16': '84ce1d86aa9837d144e45f110dcf90f879905ea93aa03f83fcc09d646b30f832',
        'rms_16': '0af402304ff7bc257c58d71f9e31f913631196a5d23895b49a1178b4c9a02ecb',
        LANDMARK: '2846ea44622ee289fe030557dc0f87cbaceab5628618832e14bed66d01db69d5'},
    'tdrive': {
        'plain_16': '666bf909389d05cfdfa2a686fd40ba077cb2316c06dbe64f0b9fce035b6bbc95',
        'rms_16': '009a19269d09c18365ac46d8947b8dd3e9bb3e966040cdfe193ab3ce6843fac9',
        LANDMARK: '9fbaa82e1fd12ce419383b2360528e3a195ef4c34cfc12f790b564445dc66dde'},
    'geolife': {
        'plain_16': 'bf9774577b5bb264bf3c6be7c85b4c7ff9ca7fa19394777bdec8dd36c91eaffe',
        'rms_16': '9eec3d3039551d954d30eace732ee79504ec31a482ffe2d22a416e5032d7d252',
        LANDMARK: '3922b2e0e7f7d2e9c30584be33b7f1ac4c105cfb99f6626b0dc103fbf1930883'},
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked_hits(rows, means, label, landmark=False):
    x = np.asarray(rows)
    # Landmark column four is recall of the GT top *50*, not coverage of the top ten.
    denom = np.array([K, K, K, 50] if landmark else [K, K, K])
    check(x.shape == (N - VAL, len(denom)) and x.dtype.kind == 'f' and
          np.all((0 <= x) & (x <= 1)) and np.array_equal(x, np.rint(x * denom) / denom) and
          np.all(np.diff(x[:, :3], axis=1) >= 0), f'{label}: invalid query scores')
    check(np.shape(means) == denom.shape and np.allclose(x.mean(0), means, rtol=0, atol=1e-12),
          f'{label}: reference means differ')
    return np.rint(x[:, :3] * K)


def load_references(dataset, root=PROJECT / 'results'):
    files = {}

    def read(name):
        raw = (root / name).read_bytes()
        files[name] = hashlib.sha256(raw).hexdigest()
        return raw

    prefix = f'trajmiq_r3/active_{dataset}'
    active = json.loads(read(prefix + '.json'))
    landmarks = json.loads(read(f'trajmiq_r4/landmarks_{dataset}.json'))
    for ref in (active, landmarks):
        check(ref['dataset'] == dataset and ref['fitting'] == [0, TRAIN] and
              ref['validation'] == [TRAIN, VAL] and ref['test'] == [VAL, N] and
              set(MEASURES).issubset(ref['measures']), 'Unmatched dataset, splits or measures')
    check(active['score_columns'] == ['scan', *COLUMNS[1:]] and
          landmarks['score_columns'] == [*COLUMNS, 'recall50'], 'Unexpected score columns')
    source, provenance = active['source'], landmarks['provenance']
    check(active['seed'] == 2021 and active['n_layers'] == 6 and source['coord_only'] and
          source['run_id'] == f'trajmiq_v3p2_{dataset}_s2021_shared', 'Wrong shared model')
    check(provenance['active'] == dict(file=f'active_{dataset}.json', sha256=files[prefix + '.json']),
          'Landmarks and active JSON do not match')
    p = provenance['protocol']
    check(p['dataset'] == dataset and p['test'] == [VAL, N] and p['gallery'] == [0, N] and
          p['self_excluded'] and p['preproc_hash'] == source['preproc_hash'], 'Unmatched gallery or preprocessing')
    hashes = {m: source['gt_float32_sha256'][m] for m in MEASURES}
    check(all(provenance['gt_float32_sha256'][m] == hashes[m] for m in MEASURES), 'Conflicting GT hashes')

    hits = {}
    with np.load(io.BytesIO(read(prefix + '.npz')), allow_pickle=False) as archive:
        for arm in ('plain_16', 'rms_16'):
            keys = [f'{arm}_{m}_test_vs_all' for m in MEASURES]
            if arm == 'rms_16' and not any(key in archive.files for key in keys):
                continue
            check(all(key in archive.files for key in keys), f'{arm}: missing paired test rows')
            row = active['runs'][arm]
            check(row['indexes'] == 1 and row['bytes'] == 16 and row['storage']['gallery_code_bytes'] == N * 16,
                  f'{arm}: expected a single shared 16B index')
            hits[arm] = np.stack([checked_hits(archive[key], row['metrics'][m]['test_vs_all'], key)
                                  for m, key in zip(MEASURES, keys)], axis=1)

    row = landmarks['runs'][LANDMARK]
    index = row['indexes']['shared']
    check(len(row['indexes']) == 1 and row['storage']['bytes_per_id'] == 16 and
          index['gallery_code_bytes'] == N * 16 and index['landmarks'] == 12 and index['endpoint_columns'] == 4 and
          index['source'] == landmarks['shared_selection']['selected_source'], 'Wrong shared landmark index')
    test = row['test']
    hits[LANDMARK] = np.stack([checked_hits(test['per_query'][m], test['metrics'][m], f'{LANDMARK} {m}', True)
                               for m in MEASURES], axis=1)
    ordered = {arm: hashlib.sha256(np.ascontiguousarray(x, dtype=np.uint8)).hexdigest() for arm, x in hits.items()}
    for arm, sha in ordered.items():
        check(sha == ORDERED_HITS_SHA256[dataset][arm], f'{arm}: recorded hits or query order changed')
    return hits, dict(files_sha256=files, ordered_hits_sha256=ordered, gt_float32_sha256=hashes,
                      run_id=source['run_id'], epoch=source['epoch'], preproc_hash=source['preproc_hash'],
                      landmark_source=index['source'])


def true_overlap(dataset, hashes):
    # Defer the benchmark dependencies so saved score validation only needs NumPy.
    import faiss
    import torch
    from trajmiq.experiments import equal_budget as budget

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(1)
    check(budget.K == K and budget.SPLITS['test_vs_all'] == (VAL, N), 'Changed top-ten protocol')
    truth = {}
    for m in MEASURES:
        gt = budget.load_gt_distance_matrix(dataset, m, PROJECT / 'data')
        check(gt.shape == (N, N) and gt.dtype == np.float32 and budget.digest(gt) == hashes[m],
              f'{m}: FP32 GT differs from recorded matrices')
        truth[m] = budget.true_neighbors(gt, VAL, N)
        del gt
    return (truth['dtw'][:, :, None] == truth['frechet'][:, None, :]).any(axis=2).sum(axis=1)


def paired_ci(delta, rng):
    # Rows are query IDs. All arms, measures (including the two-measure mean)
    # and cutoffs use the same draw. Keep integer hit units until division.
    n = len(delta)
    flat = delta.reshape(n, -1)
    draws = np.empty((BOOT, flat.shape[1]))
    prob = np.full(n, 1 / n)
    for lo in range(0, BOOT, 100):
        counts = rng.multinomial(n, prob, size=min(100, BOOT - lo))
        draws[lo:lo + len(counts)] = counts @ flat
    ci = np.percentile(draws, [2.5, 97.5], axis=0).T / (2 * K * n)
    return ci.reshape(*delta.shape[1:], 2)


def by_measure(x):
    return dict(zip((*MEASURES, 'mean'), x.tolist()))


def summarize(hits, overlap):
    check(overlap.shape == (N - VAL,) and overlap.dtype.kind in 'iu' and np.all((0 <= overlap) & (overlap <= K)),
          'Invalid overlap counts')
    # Any common top ten can count each ID once, plus at most |DTW ∩ Frechet|
    # extra hits. TrajMIQ shares codes but not rankings, so this only binds L.
    ceiling = K + overlap
    bad = np.flatnonzero(hits[LANDMARK][:, :, 0].sum(axis=1) > ceiling)
    if len(bad):
        raise ValueError(f'Identical-ranking ceiling violated at query {VAL + bad[0]}')
    scale = 2 * K
    units = {arm: np.concatenate((2 * h, h.sum(axis=1, keepdims=True)), axis=1) for arm, h in hits.items()}
    trajmiqs = [arm for arm in units if arm != LANDMARK]
    rng = np.random.default_rng(SEED)

    def group(lo, hi):
        mask = (overlap >= lo) & (overlap <= hi)
        n = int(mask.sum())
        if not n:
            return dict(n=0, mean_overlap=None, identical_ceiling10=None, scores=None, paired=None)
        rows = {arm: x[mask] for arm, x in units.items()}
        scores = {arm: by_measure(x.mean(0) / scale) for arm, x in rows.items()}
        delta = np.stack([rows[arm] - rows[LANDMARK] for arm in trajmiqs], axis=1)
        ci = paired_ci(delta, rng)
        paired = {arm: dict(delta=by_measure(delta[:, i].mean(0) / scale), ci95=by_measure(ci[i]))
                  for i, arm in enumerate(trajmiqs)}
        return dict(n=n, mean_overlap=float(overlap[mask].mean()), identical_ceiling10=float(ceiling[mask].mean() / scale),
                    scores=scores, paired=paired)

    return dict(overall=group(0, K), bins={f'{lo}-{hi}': group(lo, hi) for lo, hi in BINS},
                by_overlap={str(k): group(k, k) for k in range(K + 1)},
                per_query=[dict(qid=VAL + i, overlap=int(o), identical_ceiling10=float(ceiling[i] / scale),
                                scores={arm: by_measure(x[i] / scale) for arm, x in units.items()})
                           for i, o in enumerate(overlap)])


def run(dataset):
    hits, provenance = load_references(dataset)
    overlap = true_overlap(dataset, provenance['gt_float32_sha256'])
    return dict(dataset=dataset, provenance=provenance, measures=MEASURES, score_columns=COLUMNS,
                primary='plain_16', secondary='rms_16' if 'rms_16' in hits else None, comparator=LANDMARK,
                test=[VAL, N], gallery=[0, N], self_excluded=True,
                protocol='Ascending query ID, half-open ranges. FP32 GT ties by ID. Overlap is the size of the '
                         'DTW and discrete Frechet true top-ten intersection; bins are fixed and inclusive. '
                         'Scores are fractions of each true top ten found at 10/50/250; mean weights the two equally. '
                         'OUR shared 16B landmark ranking is identical across measures; its mean recall at 10 '
                         'cannot exceed (10 + overlap)/20. Shared 16B TrajMIQ uses measure-specific rankings.',
                bootstrap=dict(seed=SEED, replicates=BOOT, contrast='TrajMIQ minus ours_shared_16, fractions',
                               method='Pointwise paired query percentile 95% within each group; [low, high] per '
                                      'score column. Conditional on frozen fits and gallery, not seed variability.'),
                **summarize(hits, overlap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(ORDERED_HITS_SHA256), required=True)
    parser.add_argument('--out', type=Path, required=True, help='New JSON file; never overwritten')
    args = parser.parse_args()
    if os.path.lexists(args.out):
        parser.error(f'Refusing to overwrite {args.out}')
    payload = json.dumps(run(args.dataset), allow_nan=False, separators=(',', ':'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        f.write(payload + '\n')
    print('DISAGREEMENT COMPLETE', args.out, flush=True)


if __name__ == '__main__':
    main()
