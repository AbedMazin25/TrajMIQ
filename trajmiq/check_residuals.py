"""Portable CPU exercise of the actual residual fitter and the paired scan kernel."""
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from trajmiq.experiments.residual_student import fit_rd_rq16_on_train, METRICS4
from trajmiq.experiments.matched_scan import common_scan, residual


def fit(rng):
    # Nine nonconstant blocks force the same width split, not the same allocation.
    x = np.zeros((4096, 128), np.float32)
    x[:, :72] = rng.normal(size=(len(x), 72))
    gates = {m: rng.uniform(.95, 1.05, 128).astype('f') for m in METRICS4}
    mean, scale, weighted, allocation, stages, decoded = fit_rd_rq16_on_train(x,gates)
    assert sum(allocation) == 16 and sum(bool(n) for n in allocation)==9, allocation
    assert all(a==len(s) for a,s in zip(allocation,stages))
    assert np.isfinite(scale).all() and (scale>0).all()
    np.testing.assert_allclose((x-mean)*scale,weighted)
    blocks = [b for b, s in enumerate(stages) if s]
    ordered = [(b, stages[b][0]) for b in blocks]
    ordered.extend((b, item) for b in blocks for item in stages[b][1:])
    code = np.ascontiguousarray(np.column_stack([c for _,(c,_) in ordered]))
    assert code.nbytes == len(x)*16
    first = np.zeros_like(decoded)
    for b in blocks:
        c,book = stages[b][0]
        first[:,8*b:8*b+8] = book[c]
    err = lambda y: np.mean(np.sum((weighted-y)**2,axis=1))
    assert err(decoded)<err(first)<err(0)
    print('Allocation:',allocation, 'training error (mean, first, residual):',*(round(float(err(y)),4) for y in (0,first,decoded)))
    return code,ordered,weighted,decoded


def scan(code, ordered, weighted, decoded):
    # The sampled screen reads up through row 4095*244, so use full scoring here.
    first,rest = map(np.ascontiguousarray,(code[:,:9],code[:,9:]))
    q = 17
    lut = np.empty((16,256),np.float32)
    pairs,products = [],[]
    for i,(b,(_,book)) in enumerate(ordered):
        v = weighted[q,8*b:8*b+8]
        lut[i] = (np.sum((v-book)**2,axis=1) if i<9 else np.sum(book**2,axis=1)-2*(book@v))
        for j in range(i):
            if ordered[j][0] == b:
                pairs.append((j,i))
                products.append(2*(ordered[j][1][1]@book.T))
    pa,pb = np.asarray(pairs,dtype=np.int32).T.copy()
    tables = (lut,pa,pb,np.arange(7,dtype=np.int32),np.arange(len(pa),dtype=np.int32),np.stack(products))
    top,n = common_scan(first,rest,lut,residual,tables,q,250,False,True)
    # Compare against direct decoding, allowing FP32 roundoff at the boundary.
    distances = ((decoded.astype('d')-weighted[q])**2).sum(axis=1)
    distances[q] = np.inf
    assert n == len(code)-1 and len(set(top))==250 and q not in top and min(top)>=0
    np.testing.assert_allclose(distances[top],np.sort(distances)[:250],rtol=2e-6,atol=1e-5)
    print('PASS: 16 bytes per record; top 250 agree with explicit decoding within FP32 tolerance.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    scan(*fit(np.random.default_rng(2021)))
