#!/usr/bin/env python3
"""Matched 10K adapter for the authors' LB-TrajRep point-hard scoring routines.

Use python -m trajmiq.experiments.lbtrajrep from the repository root and pass --archive as an absolute path. No downloading,
source extraction, external CLI invocation, network calls, or upstream data files.
The pinned release lacks tools/landmark_embedding.py imported by train.py. Use
its other public CPU minimum-distance function with eps=0 for Eq. 7. This is an
adapted evaluation of candidate ranking, NOT a reproduction of author timings,
an exact query engine, or an implementation of a new certified pruning bound.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
from time import perf_counter
from types import SimpleNamespace
from typing import List, Tuple
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
PROJECT = Path.cwd()
from trajmiq.core.preprocess import load_raw_dataset, IsotropicNormalizer
from trajmiq.training import load_gt_distance_matrix

COMMIT='adda27cf801ce3be87dc220490b0deec01231972'
SOURCES={
    'pivot_selection':('70cf7d64948520ccaeecc65c2399ab42049996872fe8be01fc6d3bdad552cff3',
                       ('traj_to_np','_build_traj_stack','_phi_min_dist_all_trajs','build_point_pool',
                        'select_points_random','_sample_hard_pairs_from_D','select_points_hard_greedy_fast_mac')),
    'test_methods':('b1941ea68c12efda65f6f402865a76ac764b64ede9be4e5e3a73e4db1eaddd3d',('pivot_lb_scores_from_phi',)),
    'start_end_lb':('86169f6f5fafa88de03b7b23e2b3f18377f1d13122a12cc208c54cdcd519f521',('start_end_lb',))}
N,TRAIN,VAL,SEED=10000,6000,7000,666


def upstream(path):
    # Only named, individually inspected definitions from exactly the reviewed
    # files. Never import the archive, amend sys.path with it, or unpack it.
    if not path.is_absolute() or path.stat().st_size>16_000_000:raise ValueError('Unexpected source archive')
    env={'np':np,'torch':torch,'Array':np.ndarray,'List':List,'Tuple':Tuple,
         'function':SimpleNamespace(resolve_torch_device=lambda device:torch.device('cpu'))}
    with tarfile.open(path,'r:gz') as archive:
        if archive.pax_headers.get('comment')!=COMMIT:raise ValueError('Unreviewed revision')
        for source,(digest,names) in SOURCES.items():
            m=archive.getmember('LB-TrajRep-main/tools/'+source+'.py')
            if not m.isfile() or m.size>100000:raise ValueError('Unexpected archive member')
            raw=archive.extractfile(m).read()
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Upstream file mismatch: '+source)
            funcs=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in names]
            if sorted(n.name for n in funcs)!=sorted(names) or any(n.decorator_list for n in funcs):
                raise ValueError('Function inventory mismatch')
            exec(compile(ast.Module(body=funcs,type_ignores=[]),source,'exec'),env)
    return SimpleNamespace(**env)


def encode(lib,trips,pivots):
    # Increasing length order reduces padding. No point is removed. Reassemble
    # the original record order before any indexing or neighbor comparison.
    order=np.argsort([len(t) for t in trips],kind='stable')
    features=np.empty((len(trips),len(pivots)),np.float32)
    for start in range(0,len(trips),256):
        ids=order[start:start+256];rows=[trips[i] for i in ids]
        pts=lib._build_traj_stack(rows,max(map(len,rows)),seed=SEED)
        for j,p in enumerate(pivots):
            features[ids,j]=lib._phi_min_dist_all_trajs(pts,p,eps=0.)
    if not np.isfinite(features).all():raise ValueError('Nonfinite landmark distances')
    return features


def top(scores,qid,k=250):
    scores[qid]=np.inf
    threshold=np.partition(scores,k-1)[k-1]
    ids=np.flatnonzero(scores<=threshold)
    return ids[np.lexsort((ids,scores[ids]))[:k]]


def run(dataset,metric,archive):
    lib=upstream(archive)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(SEED);np.random.seed(SEED)
    corpus=load_raw_dataset(PROJECT/'data',dataset)
    if len(corpus)!=N:raise ValueError('Wrong split')
    norm=IsotropicNormalizer.fit_on_train(corpus,(0,TRAIN))
    gt=load_gt_distance_matrix(dataset,metric,PROJECT/'data')
    if gt.shape!=(N,N):raise ValueError('Wrong distance matrix')
    trips=[np.ascontiguousarray(corpus.get_traj(i)[:,:2],dtype=np.float64) for i in range(N)]
    if any(not len(x) or not np.isfinite(x).all() for x in trips):raise ValueError('Invalid raw points')
    print('LB-TrajRep CPU adapter:',dataset,metric,COMMIT,'training rows',TRAIN,flush=True)
    t=perf_counter();pool=lib.build_point_pool(trips[:TRAIN],per_traj=16,seed=SEED,include_start_end=True)
    pivots=lib.select_points_hard_greedy_fast_mac(trips[:TRAIN],gt[:TRAIN,:TRAIN],pool,K=32,
        seed=SEED,pool_cand=512,anchors=512,hard_k=50,pairs_per_anchor=5,traj_subsample=0,
        stack_mode='bucket',cand_eval_bs=128,device='cpu')
    select_s=perf_counter()-t
    if pivots.shape!=(32,2) or not np.isfinite(pivots).all():raise ValueError('Invalid pivot output')
    t=perf_counter();db=encode(lib,trips,pivots)
    endpoints=metric!='hausdorff'
    end=[np.array([t[0],t[-1]]) for t in trips] if endpoints else None
    encode_s=perf_counter()-t
    print('Built',len(pivots),'pivots in',select_s,'s, encoded in',encode_s,'s',flush=True)
    def scores(rows):
        z=encode(lib,rows,pivots)
        cost=lib.pivot_lb_scores_from_phi(z,db,batch_size=32)
        if endpoints:cost=np.maximum(cost,lib.start_end_lb(rows,end).astype(np.float32))
        return cost,z
    # Validate the fallback against Eq. 7 independently, and the score against
    # the formula, including the endpoint term on the two ordered measures.
    ids=[0,3,5999,7000,9999];test,phi=scores([trips[i] for i in ids])
    for pos,q in enumerate(ids):
        x=trips[q].astype(np.float32)
        expected=np.linalg.norm(x[:,None,:]-pivots[None,:,:],axis=-1).min(0)
        if not np.allclose(phi[pos],expected,rtol=1e-6,atol=1e-9):raise ValueError('Landmark identity failed')
        for j in ids:
            approx=np.abs(expected-db[j]).max()
            if endpoints:approx=max(approx,*np.linalg.norm(end[q]-end[j],axis=1))
            if not np.isclose(test[pos,j],approx,rtol=1e-6,atol=1e-9):raise ValueError('Score mismatch')
    hits=np.empty((N-VAL,4));top10=np.empty((N-VAL,10),np.int64)
    for q in range(VAL,N,32):
        rows=trips[q:min(q+32,N)];cost,z=scores(rows)
        if not np.array_equal(z,db[q:q+len(rows)]):raise ValueError('Mismatched query embeddings')
        for off,score in enumerate(cost):
            i=q+off;pred=top(score,i);truth=top(gt[i].copy(),i,50);top10[i-VAL]=pred[:10]
            hits[i-VAL]=[len(set(pred[:n])&set(truth[:10]))/10 for n in (10,50,250)]+[len(set(pred[:50])&set(truth))/50]
    # Descriptive reference implementation time, including raw query embedding,
    # but excluding training distance computation, data loading and ground truth.
    times=[]
    for q in [0,1,2,*range(N-200,N)]:
        t=perf_counter();cost,_=scores([trips[q]]);pred=top(cost[0],q,10);elapsed=1000*(perf_counter()-t)
        if q>=N-200:
            if not np.array_equal(pred,top10[q-VAL]):raise ValueError('Batch-one ranking mismatch')
            times.append(elapsed)
    return dict(upstream=COMMIT,source_hashes={k:v[0] for k,v in SOURCES.items()},dataset=dataset,metric=metric,
        variant='PSE' if endpoints else 'PIVOT',seed=SEED,train=[0,TRAIN],test=[VAL,N],gallery=[0,N],self_excluded=True,
        preproc_hash=norm.preproc_hash,pivots=pivots.tolist(),pool_size=len(pool),anchors=512,hard_neighbors=50,
        sampled_per_anchor=5,candidates_per_step=512,selection_s=select_s,encode_s=encode_s,
        bytes_per_trip=db.nbytes//N+(32 if endpoints else 0),pivot_bytes=pivots.nbytes,
        scope='CPU adaptation; point-hard selector and scoring from published code. Missing tools/landmark_embedding.py replaced by the authors CPU _phi_min_dist_all_trajs(eps=0); CPU device resolver. FP32 point pivots and vectors; FP64 endpoints. Train-only GT supplied for pivot fitting. Direct ranking, no exact pruning. Timings for this adapter only.',
        metrics=dict(zip(['recall10','coverage50','coverage250','recall50'],hits.mean(0).tolist())),
        per_query=hits.tolist(),top10=top10.tolist(),query_ms=times,mean_ms=float(np.mean(times)),
        p95_ms=float(np.percentile(times,95)),numpy=np.__version__,torch=str(torch.__version__))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metric',choices=['hausdorff','dtw','frechet'],required=True)
    ap.add_argument('--dataset',choices=['porto','tdrive','geolife'],required=True)
    ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():ap.error('Refusing to overwrite results')
    with torch.no_grad():report=run(args.dataset,args.metric,args.archive)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:json.dump(report,f,allow_nan=False)
    print('LB ADAPTER COMPLETE',args.dataset,args.metric,report['metrics'],flush=True)
