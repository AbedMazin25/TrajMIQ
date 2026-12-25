#!/usr/bin/env python3
"""Exact ERP on the same perturbed test trips as training.run_robustness_suite.
Compare the new exact top tens to BOTH original raw and archived FP32 references.
Run on CPU from the repository root; never changes a dataset, cache, or prior result.
"""
from pathlib import Path
import argparse, hashlib, json, os, sys
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['NUMBA_NUM_THREADS']='8'
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from trajmiq.core.exact_bnb import PackedSTRTreeIndex
from trajmiq.core.preprocess import load_raw_dataset, IsotropicNormalizer
from trajmiq.experiments.exact_cpu import _brute_force_1t_topk
from trajmiq.experiments.equal_budget import true_neighbors
from trajmiq.training import load_gt_distance_matrix


def study(ds):
    corpus=load_raw_dataset(Path('data'),ds)
    norm=IsotropicNormalizer.fit_on_train(corpus,(0,6000))
    archived=json.loads(Path(f'results/trajmiq/trajmiq_v3p2_{ds}_s2021_erp/metrics.json').read_text())
    assert archived['preproc_hash']==norm.preproc_hash and list(norm.erp_gap)==archived['erp_gap']
    ref=true_neighbors(load_gt_distance_matrix(ds,'erp',Path('data')),7000,10000)
    xy,off=corpus.slice_xy_packed()
    ids=np.arange(7000,10000,dtype=np.int64)
    rng=np.random.default_rng(2027)
    result=dict(preproc=norm.preproc_hash,gap=list(norm.erp_gap),seed=2027,panels={})
    for percent in (100,75,50,25):
        if percent==100:
            x,o=xy,off
        else:
            trips=[]
            for q in ids:
                t=corpus.get_traj(int(q)); n=len(t)
                if n>4:
                    k=max(2,int(round(n*(percent/100))))
                    t=t[np.sort(rng.choice(n,size=k,replace=False))]
                trips.append(t[:,:2])
            o=off.copy();o[7001:]=off[7000]+np.cumsum([len(t) for t in trips])
            x=np.ascontiguousarray(np.vstack([xy[:off[7000]],*trips]),dtype=np.float64)
        assert len(x)==o[-1] and np.all(np.diff(o)>0) and len(o)==10001
        idx=PackedSTRTreeIndex(x,o,10000,'erp',*norm.erp_gap,train_end=6000,fanout=16)
        winners,_,_=idx.query_batch_exact(ids,k_top=10,n_threads=8)
        for q,row in zip(ids[:8],winners[:8]):
            brute,_=_brute_force_1t_topk(x[o[q]:o[q+1]],q,x,o,10000,3,*norm.erp_gap,10)
            if not np.array_equal(brute,row):raise ValueError((ds,percent,q,'reference mismatch'))
        if percent==100:clean=winners.copy()
        assert all(len(set(row))==10 and q not in row for q,row in zip(ids,winners))
        v={'top10':winners.tolist(),'xy_sha256':hashlib.sha256(x).hexdigest(),'checked':8}
        for name,truth in [('cached',ref),('original64',clean)]:
            v[name]=[len(set(a)&set(b)) for a,b in zip(winners,truth)]
        result['panels'][percent]=v
        print(ds,percent,*(sum(v[k])/300 for k in ('cached','original64')),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);out=ap.parse_args().out
    if out.exists(): raise FileExistsError(out)
    data={ds:study(ds) for ds in ('porto','tdrive','geolife')}
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('x') as f: json.dump(data,f,allow_nan=False)
