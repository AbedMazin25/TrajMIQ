#!/usr/bin/env python3
"""Reproduce the frozen joint-encoder budget sweep, adding optimized rotations.

No encoder inference or train/test crossover. All methods use the same FP32 ADC
kernel with lexicographic (cost, ID) ties. The rotation and codebook each learn
only from the first 6000 rows. The fixed metric weights define each specialist
space BEFORE rotation, so an OPQ index cannot be silently shared across them.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import faiss
import torch
import numpy as np
from trajmiq.experiments.equal_budget import (load_joint,fit_pq,load_gt_distance_matrix,
    SPLITS, METRIC_NAMES, true_neighbors, lookup_select, TRAIN, VAL, D, N)


def rotated(x, m, seed):
    rot = faiss.OPQMatrix(D,m)
    rot.niter = 20
    # Faiss's alternating rotation step and final PQ use the same centroid budget.
    inner = faiss.ProductQuantizer(D,m,8)
    inner.cp.min_points_per_centroid = 1
    inner.cp.seed = seed
    rot.pq = inner
    rot.train(np.ascontiguousarray(x[:TRAIN]))
    z = np.ascontiguousarray(rot.apply_py(x), dtype=np.float32)
    if not np.isfinite(z).all() or not np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(z,axis=1),rtol=1e-4,atol=1e-5):
        raise RuntimeError('OPQ changed the full-precision norms')
    return z


def coverage(vectors, centers, codes, first, end, truth):
    m=len(centers)
    hits=[]
    for lo in range(first,end,64):
        z=vectors[lo:min(lo+64,end)].reshape(-1,m,1,D//m)
        lut=np.sum((z-centers[None])**2,axis=-1,dtype=np.float32)
        idx=lookup_select(codes[:end],lut,lo,250)
        hit=(idx[:,:,None] == truth[lo-first:lo-first+len(idx),None,:]).any(axis=2)
        hits.append(np.column_stack([hit[:,:k].sum(1)/10 for k in (10,50,250)]))
    return np.concatenate(hits)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',required=True,choices=('porto','tdrive','geolife'))
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seed',type=int,default=2021)
    args=ap.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    npz=args.out.with_suffix('.npz')
    if args.out.exists() or npz.exists():ap.error('Refusing to overwrite a previous run')
    torch.set_num_threads(1); faiss.omp_set_num_threads(1)
    x,w,meta=load_joint(args.dataset,args.seed)
    W=np.stack([w[m] for m in METRIC_NAMES]).astype(np.float64)
    # With uniform alpha, RMS gives the original Appendix K objective. Unit-RMS
    # normalization removes differences in learned global calibration across measures.
    unit=W/np.sqrt((W**2).mean(1,keepdims=True))
    scales={'plain':np.ones(D,np.float32),'rms':np.sqrt(np.mean(W**2,0)).astype(np.float32)}
    for erp in (.1,.25,.5,.75):
        alpha=np.array([erp if m=='erp' else (1-erp)/3 for m in METRIC_NAMES])
        scales[f'unitERP{int(100*erp)}']=np.sqrt(alpha @ (unit**2)).astype(np.float32)
    report=dict(dataset=args.dataset,seed=args.seed,source=meta,faiss=faiss.__version__,
        measures=list(METRIC_NAMES),score_columns=['scan','coverage50','coverage250'],
        units='fractions; budgets are total code bytes',opq_iterations=20,
        fitting=[0,TRAIN],validation=[TRAIN,VAL],test=[VAL,N],runs={},paired={})
    arrays={}
    for b in (16,32,64):
        prepared={name:fit_pq(x*scale,b,args.seed) for name,scale in scales.items()}
        for metric in METRIC_NAMES:
            gt=load_gt_distance_matrix(args.dataset,metric,Path('data'))
            truth={k:true_neighbors(gt,*bounds) for k,bounds in SPLITS.items()}
            del gt
            phi=np.ascontiguousarray(x*w[metric]);m=b//4
            for name in [*scales,'separate','opq']:
                t=perf_counter()
                if name in scales:
                    a=scales[name]; codes,book=prepared[name]
                    factor=np.divide(w[metric],a,out=np.zeros_like(a),where=a>0)
                    book=book*factor.reshape(b,1,D//b);z=phi
                else:
                    z=rotated(phi,m,args.seed) if name=='opq' else phi
                    codes,book=fit_pq(z,m,args.seed)
                key=f'{name}_{b}'
                result=report['runs'].setdefault(key,dict(indexes=1 if name in scales else 4,bytes=b,metrics={}))
                assert codes.nbytes*result['indexes']==N*b
                row={}
                for split,bounds in SPLITS.items():
                    scores=coverage(z,book,codes,*bounds,truth[split]);row[split]=scores.mean(0).tolist()
                    arrays[f'{key}_{metric}_{split}']=scores
                result['metrics'][metric]=row
                print(args.dataset,key,metric,row['test_vs_all'],round(perf_counter()-t,2),flush=True)
    for key,v in report['runs'].items():
        for split in SPLITS:
            scores=np.stack([arrays[f'{key}_{metric}_{split}'] for metric in METRIC_NAMES])
            arrays[key+'_'+split]=scores.mean(0)
            v[split]=dict(macro=scores.mean((0,1)).tolist(),worst=scores.mean(1).min(0).tolist())
    # Predefined primary comparisons. The optional workload schedule uses only validation scores.
    for b in (16,32,64):
        keys=[f'{n}_{b}' for n in scales]
        selected=max(keys,key=lambda k:report['runs'][k]['val_vs_trainval']['macro'][0])
        report.setdefault('selected_by_validation',{})[b]=selected
        rng=np.random.default_rng(args.seed)
        diff=np.column_stack([arrays[f'plain_{b}_test_vs_all']-arrays[f'{k}_{b}_test_vs_all'] for k in ('separate','opq')]);n=len(diff)
        samples=np.concatenate([rng.multinomial(n,np.full(n,1/n),size=100)@diff/n for _ in range(100)])
        report['paired'][b]=dict(contrast='plain minus separate, then plain minus opq, each in score_columns order',
            mean=diff.mean(0).tolist(),ci95=np.percentile(samples,[2.5,97.5],axis=0).tolist())
        print('Budget',b,'selected',selected,'paired',report['paired'][b],flush=True)
    with npz.open('xb') as f:np.savez_compressed(f,**arrays)
    with args.out.open('x') as f:json.dump(report,f,allow_nan=False,indent=2)
    print('BUDGET COMPLETE',args.out,flush=True)

if __name__=='__main__': main()
