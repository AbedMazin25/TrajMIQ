#!/usr/bin/env python3
"""Recompute reported comparisons from exported scores. Python 3.9+, standard library only."""
import argparse
import csv
import gzip
import hashlib
import random
import statistics as st
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = ('hausdorff', 'dtw', 'frechet', 'erp')
DATA = ('porto', 'tdrive', 'geolife')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fmt(x, places=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def rows(name):
    path = ROOT / 'evidence' / name
    opener = gzip.open if name.endswith('.gz') else open
    with opener(path, 'rt', encoding='ascii', newline='') as f:
        yield from csv.DictReader(f, delimiter='\t')


def integrity():
    manifest = (ROOT / 'SHA256SUMS').read_text(encoding='ascii').splitlines()
    for line in manifest:
        digest, name = line.split('  ', 1)
        path = ROOT / name
        check(ROOT in path.resolve().parents and not path.is_symlink(), 'Invalid path: ' + name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'File changed: ' + name)
    print(f'Files verified: {len(manifest)}')


def specialists():
    scores = defaultdict(dict)
    for d in rows('specialists.tsv'):
        cell = scores[d['dataset'], d['measure']]
        name = d['method']
        check(name not in cell, 'Duplicate method')
        cell[name] = [100 * float(d[key]) for key in ('pq16','opq16')]
        check(all(0 <= v <= 100 for v in cell[name]), 'Invalid recall')
    print('\nTable 3: direct recall@10 (%) on the 10K datasets, specialist / best baseline')
    print('dataset  measure          PQ16            OPQ16')
    wins = [0, 0]
    baseline_sets = set()
    for ds in DATA:
        for m in METRICS:
            cell = scores[ds, m]
            check(len(cell) == 10, 'Expected one specialist and nine competitors')
            ours = cell['TrajMIQ']
            competitors = sorted(set(cell) - {'TrajMIQ'})
            baseline_sets.add(tuple(competitors))
            fields = []
            for j in (0, 1):
                other = max(cell[k][j] for k in competitors)
                wins[j] += ours[j] > other
                fields.append(f'{fmt(ours[j])}/{fmt(other)}')
            print(f'{ds:8} {m:11} {fields[0]:>12}     {fields[1]:>12}')
    check(len(baseline_sets) == 1 and len(scores) == 12 and wins == [11, 12], 'Specialist result mismatch')
    print(f'Wins: {wins[0]}/12 with PQ and {wins[1]}/12 with OPQ. These are two matched protocols.')


def layouts():
    data = {}
    for d in rows('geolife.tsv'):
        k = (int(d['seed']), d['layout'], d['selection'], d['test'])
        check(k not in data and 0 <= int(d['hits']) <= int(d['possible']) == 120000, 'GeoLife record')
        data[k] = int(d['hits'])
    check(len(data) == 75, 'GeoLife panel incomplete')
    print('\nAppendix N: GeoLife direct recall@10 (%), mean over 3 seeds and 4 measures')
    for sel, test, expected in [('fp32','fp32','-1.45'), ('fp32','pq16','6.68'), ('pq16','pq16','3.34')]:
        def counts(layout):
            return [data[s, layout, sel, test] for s in (2021,2022,2023)]
        left, right = counts('structured'), counts('dense')
        gap = (sum(left)-sum(right))/3600
        check(fmt(gap) == expected and all((a-b)*gap > 0 for a,b in zip(left,right)), 'Layout comparison')
        print(f'Select {sel:4} / test {test:4}: TrajMIQ {fmt(sum(left)/3600,3)}, '
              f'dense {fmt(sum(right)/3600,3)}, difference {fmt(gap)} points')


def interval(values):
    # Each value represents one complete query ID, not a single metric or hit.
    rng = random.Random(2021)
    bs = [sum(rng.choices(values, k=len(values)))/len(values) for _ in range(10000)]
    q = st.quantiles(bs, n=40, method='inclusive')
    return [fmt(q[0]), fmt(q[-1])]


def fixed_vectors(bootstrap):
    blocks = list(rows('allocation.tsv'))
    budget = [int(r['bytes']) for r in blocks]
    check(budget == [2,1,0,0,0,0,2,2,2,1,0,0,1,0,3,2], 'Unexpected allocation')
    error = [float(d['centered_uniform']) for d in blocks]
    retained = sum(e for n,e in zip(budget,error) if n)
    check(fmt(100*retained/sum(error)) == '99.64', 'Training error share')
    print('\nAppendix AG: block bytes', budget, 'total', sum(budget))
    print('Weighted training error, centered uniform / residual:', fmt(sum(error),3), '/',
          fmt(sum(float(d['residual']) for d in blocks),3))
    hits = defaultdict(dict)
    for d in rows('gallery.tsv.gz'):
        method = d['method']
        key = int(d['draw']), d['measure']
        value = int(d['hits250'])
        check(key not in hits[method] and 0 <= value <= 10, 'Invalid gallery record')
        if method != 'landmarks':
            check(0 <= int(d['hits10']) <= value <= int(d['hits500']) <= 10, 'Non-monotone coverage')
        hits[method][key] = value
    means = {}
    expected = {'original':'97.96', 'opq4':'71.28', 'plain':'72.97', 'scaled':'85.19',
                'nine':'84.10', 'uniform':'85.58', 'residual':'94.94', 'landmarks':'94.90'}
    check(set(hits) == set(expected), 'Unexpected gallery arm')
    print('Table 5: full scans, mean coverage at depth 250 (%)')
    for method, target in expected.items():
        z = hits[method]
        check(len(z)==4000, 'Incomplete gallery sample')
        means[method] = [2.5*sum(z[i,m] for m in METRICS) for i in range(1000)]
        actual = fmt(st.fmean(means[method]))
        print(f'  {method:11} {actual}')
        check(actual == target, 'Coverage mismatch: '+method)
    for method, expected_gap in [('plain','21.97'),('uniform','9.36'),('landmarks','0.04')]:
        differences = [x-y for x,y in zip(means['residual'],means[method])]
        check(fmt(st.fmean(differences)) == expected_gap, 'Paired gap')
        print('Residual minus', method, fmt(st.fmean(differences)), 'points')
        if bootstrap:
            ci = interval(differences)
            print('  paired 95% interval:', *ci)
            if method == 'uniform':
                check(ci == ['8.75','9.97'], 'Allocation interval')


def serving(bootstrap):
    cases = defaultdict(dict)
    for d in rows('requests.tsv.gz'):
        key = d['method'], int(d['depth']), int(d['screen']), int(d['direct'])
        request = int(d['draw']), d['measure']
        h = int(d['hits'])
        ns = sum(int(d[name+'_ns']) for name in ('encode','scan','refine'))
        traffic = int(d['aligned_bytes'])
        check(request not in cases[key] and ns>0 and 0<=h<=10, 'Request record')
        check((traffic>0)==bool(key[3]) and traffic%4096==0, 'Direct I/O count')
        check(key[1]<=int(d['scored'])<=999999, 'Survivor count')
        cases[key][request] = h,ns
    check(len(cases)==11 and sum(len(v) for v in cases.values())==44000, 'Incomplete request panel')
    print('\nTable 5 / Appendix AG: complete requests, 1,000 queries × 4 measures')
    print('storage  scan   C   query     recall%   ERP%   mean ms   p95 ms')
    expected = {'50K':('96.87','9.77'), '200K':('97.40','9.78'), 'LM':('97.09','7.79')}
    for (a,c,s,d),panel in sorted(cases.items(),key=lambda item:item[0][::-1]):
        check(len(panel)==4000, 'Incomplete request group')
        if d:
            check(all(v[0]==cases[a,c,s,0][k][0] for k,v in panel.items()), 'Direct vs RAM hits')
        times = [v[1]/1e6 for v in panel.values()]
        avg = fmt(sum(v[0] for v in panel.values())/400)
        erp = fmt(sum(panel[i,'erp'][0] for i in range(1000))/100)
        latency = fmt(st.fmean(times))
        p95 = fmt(st.quantiles(times,n=100,method='inclusive')[94])
        print(f'{"NVMe" if d else "RAM":8} {"screen" if s else "full":6} {c:3} {a:5} {avg:10} {erp:7} {latency:8} {p95:8}')
        if (c,s,d)==(500,1,0):
            check((avg,latency)==expected[a], 'Matched serving row: '+a)
    def delta(i,m):
        return 10*(cases['200K',500,1,0][i,m][0]-cases['LM',500,1,0][i,m][0])
    for metrics in (METRICS,('erp',)):
        differences = [st.fmean(delta(i,m) for m in metrics) for i in range(1000)]
        print('200K minus landmarks at 500,', 'all measures' if len(metrics)>1 else 'ERP', fmt(st.fmean(differences)), 'points')
        if bootstrap:
            print('  paired 95% interval:',*interval(differences))


def perturbation():
    print('\nAppendix AF: recovery of original neighbors after subsampling (exact ERP / specialist, %)')
    data = list(rows('subsampling.tsv'))
    check(len(data)==9,'Missing perturbation panels')
    for r in data:
        vals = [fmt(100*int(r[k])/int(r['possible'])) for k in ('erp_hits','model_hits')]
        print(r['dataset'],r['retained']+'% retained:', ' / '.join(vals))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap',action='store_true',help='10,000 paired resamples for key comparisons')
    opts = parser.parse_args()
    integrity()
    specialists()
    layouts()
    fixed_vectors(opts.bootstrap)
    serving(opts.bootstrap)
    perturbation()
    print('\nPASS: exported evidence checks. No training or timing reruns were performed.')
