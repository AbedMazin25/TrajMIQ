#!/usr/bin/env python3
"""Re-fit weighted quantizers on the frozen, matched GeoLife layouts.

Reuses only the validated CPU gallery and gate dumps. Plain PQ16 codes have to
match the original sweep byte for byte. Does not touch training or live timers.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import faiss
import numpy as np
from trajmiq.experiments.equal_budget import METRIC_NAMES,TRAIN,VAL,N,fit_pq,lookup_select,true_neighbors,load_gt_distance_matrix
from trajmiq.experiments.budget_opq import coverage


def evaluate(folder, truths):
    run=json.loads((folder/'coverage.json').read_text())
    psi=np.load(folder/'psi.npy',allow_pickle=False)
    assert psi.shape==(N,128) and run['selection']=='pq16'
    w=np.stack([np.asarray(run['weights'][m],np.float32).ravel() for m in METRIC_NAMES])
    w64=w.astype(np.float64)
    unit=w64/np.mean(w64**2,axis=1,keepdims=True)**.5
    scales={'plain':np.ones(128,dtype=np.float32),'rms':np.sqrt((w64**2).mean(0)).astype(np.float32),
            'normalized':np.sqrt((unit**2).mean(0)).astype(np.float32)}
    result={}
    for b in (16,32,64):
        for label,scale in scales.items():
            codes,book=fit_pq(psi*scale,b,1234)
            if b==16 and label=='plain':
                assert hashlib.sha256(codes).hexdigest()==run['code_sha256'], 'Baseline gallery mismatch'
            rows=[]; val=[]
            for idx,m in enumerate(METRIC_NAMES):
                factor=np.divide(w[idx],scale,out=np.zeros_like(scale),where=scale>0)
                weighted=book*factor.reshape(b,1,-1)
                val.append(coverage(psi*w[idx],weighted,codes,TRAIN,VAL,truths[m][0]))
                rows.append(coverage(psi*w[idx],weighted,codes,VAL,N,truths[m][1]))
            x=np.stack(rows);avg=x.mean((0,1));key=f'{b}_{label}'
            result[key]=dict(val=np.stack(val).mean((0,1)).tolist(),test=avg.tolist(),
                by_metric=dict(zip(METRIC_NAMES,x.mean(1).tolist())),worst=x.mean(1).min(0).tolist())
            if key=='16_plain':
                assert np.max(np.abs(avg-np.asarray(run['macro']['test'])[[0,2,7]])) < 1e-4
            print(folder.name,key,avg,flush=True)
    return result


def paired_depths(root, arms, reps=10000):
    # Invert the full rank CDF, not only the coarse grid, for a descriptive
    # test-set crossing. Each bootstrap sample uses the SAME trip weights across
    # four measures and all layouts. Store paired differences on the fixed grid.
    budgets=np.array([10,20,50,75,100,150,200,250,500,1000])
    target=np.array([80,90,95,98])
    score={};cross={}; curves={}
    for arm in arms:
        with np.load(root/(arm+'_pq16')/'coverage.npz',allow_pickle=False) as raw:
            rank=np.stack([raw[m+'_ranks'] for m in METRIC_NAMES],axis=1)
            assert rank.shape==(N-VAL,4,10) and rank.min()>0 and rank.max()<=1001
            score[arm]=np.stack([(rank<=c).mean((1,2)) for c in budgets],axis=1)
            assert np.allclose(score[arm],np.stack([raw[m] for m in METRIC_NAMES]).mean(0))
        flat=rank.reshape(len(rank),40)
        crossing=np.sort(flat.ravel())[target*flat.size//100-1]
        cross[arm]=crossing.tolist()
        # Record the complete mean curve for any subset of budgets to plot later.
        curves[arm]=(np.cumsum(np.bincount(flat.ravel(),minlength=1002))[10:1001]/flat.size).tolist()
    delta=np.column_stack([score['structured']-score[k] for k in arms if k!='structured'])
    rng=np.random.default_rng(2021);size=N-VAL
    samples=np.concatenate([rng.multinomial(size,np.full(size,1/size),size=100)@delta/size for _ in range(reps//100)])
    differences=delta.mean(0).reshape(-1,len(budgets))
    intervals=np.quantile(samples,[.025,.975],axis=0).reshape(2,-1,len(budgets))
    return dict(grid=budgets.tolist(),targets_percent=target.tolist(),observed_test_crossings=cross,
        full_curve_10_to_1000=curves,replicates=len(samples),bootstrap_unit='test query ID, paired over methods and measures',
        comparator_order=[a for a in arms if a!='structured'],structured_minus=differences.tolist(),ci95=intervals.tolist())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();faiss.omp_set_num_threads(1)
    if args.out.exists():ap.error('Output exists')
    arms=['structured','dense','grouped','no_polar']
    folders=[args.root/(a+'_pq16') for a in arms]
    metadata=[json.loads((p/'coverage.json').read_text())['protocol'] for p in folders]
    for arm,meta in zip(arms,metadata):
        assert meta['arm']==arm and meta['dataset']=='geolife' and meta['seed']==2021 and meta['epochs']==36
        assert meta['stage1_sha256']==metadata[0]['stage1_sha256'] and meta['active']==metadata[0]['active']
    truth={}
    for m in METRIC_NAMES:
        gt=load_gt_distance_matrix('geolife',m,Path('data'))
        truth[m]=(true_neighbors(gt,TRAIN,VAL),true_neighbors(gt,VAL,N));del gt
    result=dict(protocol=metadata,columns=['scan','coverage50','coverage250'],depth=paired_depths(args.root,arms))
    result['weighted']={a:evaluate(folder,truth) for a,folder in zip(arms,folders)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as handle:json.dump(result,handle,allow_nan=False)
    print('CONTROLS COMPLETE',args.out)

if __name__=='__main__':main()
