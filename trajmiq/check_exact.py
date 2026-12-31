"""CPU regression: compare ordered top-10 IDs with exhaustive binary64 search.
Run python -m trajmiq.check_exact. No model or dataset required.
"""
import json
import numpy as np
import numba

from trajmiq.core.exact_bnb import PackedSTRTreeIndex, metric2d_ieee

rng = np.random.default_rng(1907)
gap = (0., 0.)
t = np.arange(2000, dtype=np.float64)
long = np.column_stack((t / 32, (t % 7) / 16))
line = np.array([[-3., 0.], [0., 0.], [2., 0.], [4., 0.]])
paths = [
    [gap], [(1., 1.)], [gap, gap, gap], line, line[::-1],
    [gap, (1., 1.), (1., 1.), gap], long, long[::-1],
    [(1e6, -1e6), (999999.5, -1e6)],
    [(1. + 1e-200, 1.), (np.nextafter(1., 2.), 1.)],
]
paths.extend([[gap]] * 14)  # ties straddle rank 10, even after self-exclusion
while len(paths) < 120:
    n = rng.integers(1, 33)
    paths.append(rng.integers(-64, 65, (n, 2)).cumsum(axis=0) / 16)
paths = [np.ascontiguousarray(p, dtype=np.float64) for p in paths]
xy = np.concatenate(paths)
offsets = np.cumsum([0] + list(map(len, paths)), dtype=np.int64)
rows = []
for m, name in enumerate(('hausdorff', 'dtw', 'frechet', 'erp')):
    tree = PackedSTRTreeIndex(xy, offsets, len(paths), name, *gap)
    for i, q in enumerate(paths[:10]):
        ranked = sorted((metric2d_ieee(q, p, m, *gap), j)
                        for j, p in enumerate(paths) if j != i)
        want = [j for d, j in ranked[:10]]
        tied = ranked[9][0] == ranked[10][0]
        assert i != 0 or tied
        # Reverse high-ID duplicates plus repeated, excluded, and invalid IDs.
        seeds = np.array([i, -1, 120, 23, 23, *range(22, 12, -1)], dtype=np.int64)
        for mode, init in [('cold', None), ('warm', seeds)]:
            got, calls = tree.query_single(q, k_top=10, exclude_id=i, init_cands=init)
            if got.tolist() != want:
                raise AssertionError((name, i, mode, want, got.tolist()))
            rows.append(dict(metric=name, query=i, length=len(q), mode=mode,
                             tied_at_cut=tied, ids=got.tolist(), calls=int(calls)))
print(json.dumps(dict(numpy=np.__version__, numba=numba.__version__, database=len(paths),
                      passed=len(rows), tied_runs=sum(r['tied_at_cut'] for r in rows),
                      rows=rows), indent=2))
