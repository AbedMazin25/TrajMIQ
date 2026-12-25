#!/usr/bin/env python3
"""Paired query bootstrap for completed shared_controls runs.

From the repository root: python3 -m trajmiq.experiments.control_intervals results/trajmiq_r1_geo
Requires the original *_test.npz and summary.json per arm. Never estimates
query uncertainty from a published average. Standard Python; no model or GPU.
"""
import argparse
import ast
import json
from pathlib import Path
from random import Random
import statistics
import struct
import zipfile

ARMS = ('structured', 'dense', 'grouped', 'no_polar')
METRICS = ('hausdorff', 'dtw', 'frechet', 'erp')
RULES = ('fp32', 'pq16', 'refined')
N = 3000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_scores(archive, key):
    # This writer emits a length-3000 float vector in query-ID order. Use only
    # those numeric formats, so the analysis also runs on the Mac without NumPy.
    member = archive.getinfo(key + '.npy')
    check(member.file_size <= 8*N + 8192, 'Unexpected query array size')
    data = archive.read(member)
    check(data[:6] == b'\x93NUMPY' and data[6] in (1, 2, 3), 'Unsupported NPY format')
    start = 10 if data[6] == 1 else 12
    end = start + int.from_bytes(data[8:start], 'little')
    header = ast.literal_eval(data[start:end].decode('ascii'))
    dtype = header['descr']
    check(header['shape'] == (N,) and dtype in ('<f4', '<f8', '>f4', '>f8'), f'Bad array for {key}')
    fmt = dtype[0] + str(N) + ('d' if dtype[-1]=='8' else 'f')
    scores = struct.unpack(fmt, data[end:])
    check(all(0 <= x <= 1 and abs(round(x*10)-x*10)<1e-5 for x in scores), f'Invalid HR@10: {key}')
    return [round(x * 10) for x in scores]


def load(folder, seed):
    ref = None
    scores = {}
    for arm in ARMS:
        path = folder / f'{arm}_s{seed}'
        summary = json.loads((path / 'summary.json').read_text())
        p = summary['protocol']
        check(p['arm'] == arm and p['seed'] == seed and p['train_end']==6000 and p['val_end']==7000, str(path))
        settings = {k:v for k,v in p.items() if k not in ('arm','training_including_selection_sec')}
        if ref is None:
            ref = settings
        check(settings == ref, 'Unmatched configurations: ' + arm)
        for rule in RULES:
            test = summary['test'][rule]
            with zipfile.ZipFile(path / f'{rule}_test.npz') as archive:
                for score in RULES:
                    by_metric = {}
                    for metric in METRICS:
                        x = read_scores(archive, metric+'_'+score)
                        check(abs(statistics.mean(x)/10-test['by_metric'][metric][score])<1e-7, 'Mean mismatch')
                        by_metric[metric] = x
                    # Keep all four measurements on each test ID together.
                    by_metric['macro'] = [sum(group)/4 for group in zip(*by_metric.values())]
                    check(abs(statistics.mean(by_metric['macro'])/10-test['macro'][score])<1e-7, 'Macro mismatch')
                    scores[arm,rule,score] = by_metric
    return ref, scores


def interval(left, right, draws, rng):
    # The discrete distribution of paired differences is sufficient for a
    # one-dimensional bootstrap of the paired mean. Sample query-level deltas,
    # never the arms independently. Units: each hit is ten percentage points.
    delta = [a-b for a,b in zip(left,right)]
    check(len(delta)==N,'Pair count mismatch')
    # Sampling uniform indices is faster here than constructing categorical CDFs.
    samples = sorted(10 * sum(rng.choices(delta, k=N))/N for _ in range(draws))
    def quantile(p):
        k = (draws-1)*p
        i = int(k)
        return samples[i] + (k-i)*(samples[i+1]-samples[i])
    return dict(delta_pp=10*statistics.mean(delta), ci95_pp=[quantile(.025),quantile(.975)],
                improved=sum(x>0 for x in delta), unchanged=delta.count(0), worse=sum(x<0 for x in delta))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--seed', type=int, default=2021)
    ap.add_argument('--draws', type=int, default=10000)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    if args.draws<1000: ap.error('Use at least 1000 bootstrap draws')
    if args.out and args.out.exists(): ap.error('Refusing to overwrite saved results')
    protocol, data = load(args.folder, args.seed)
    out = dict(protocol=protocol, replicates=args.draws, query_ids=[7000,10000],
               scope='Pointwise paired query percentile intervals for a fixed collection, split and fit; not seed variation.',
               contrasts={})
    comparisons = [('fp32','fp32','dense'),('fp32','pq16','dense'),('pq16','pq16','dense'),
                   ('pq16','refined','dense'),('pq16','pq16','grouped'),('pq16','pq16','no_polar'),
                   ('refined','refined','dense'),('refined','refined','grouped')]
    for select,score,other in comparisons:
        fields = ('macro',*METRICS) if (select,score,other)==('pq16','pq16','dense') else ('macro',)
        key = f'structured_minus_{other}__selection_{select}__score_{score}'
        out['contrasts'][key]={}
        for m in fields:
            diff = interval(data['structured',select,score][m], data[other,select,score][m], args.draws, Random(args.seed))
            out['contrasts'][key][m] = diff
            lo,hi=diff['ci95_pp']
            print(f'{key} {m}: {diff["delta_pp"]:+.3f} points [{lo:+.3f}, {hi:+.3f}]',flush=True)
    if args.out:
        with args.out.open('x') as f: json.dump(out,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
