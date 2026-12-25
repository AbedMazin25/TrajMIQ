#!/usr/bin/env python3
"""Porto-1M labels for the point-hard landmark adapter and a disjoint validation panel.

From the repository root: python3 -m trajmiq.experiments.landmark_labels --out results/trajmiq_r5/labels
Compute only the exact 512 rows used by the greedy selector, rather than a 50K
square matrix. Validation queries cannot see any of the 200 benchmark trips.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import numba as nb
from trajmiq.core.preprocess import IsotropicNormalizer,load_raw_dataset
from trajmiq.core.constants import METRIC_NAME_TO_ID
from trajmiq.experiments._distance_kernels import compute_query_to_db

N,TRAIN,VALID_END,TEST_START=1000000,50000,51000,999800
METRICS=('hausdorff','dtw','frechet')
HASH='e2175191e91dfdf2'
OFFSET_SHA='5038585fc2ba76dd5f60344c068a5419392c695e8a5941b0f2e9bc604b78b3d7'


def ids():
    return (np.random.default_rng(666).choice(TRAIN,512,replace=False).astype(np.int64),
            np.random.default_rng(2021).choice(np.arange(TRAIN,VALID_END,dtype=np.int64),64,replace=False))


def top10(row,q):
    values=row.copy();values[q]=np.inf
    cutoff=np.partition(values,9)[9]
    eligible=np.flatnonzero(values<=cutoff)
    return eligible[np.lexsort((eligible,values[eligible]))[:10]]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=12,choices=range(1,17))
    args=ap.parse_args()
    if args.out.exists():ap.error('Use a new directory')
    nb.set_num_threads(args.threads)
    if nb.config.DISABLE_JIT or nb.get_num_threads()!=args.threads:raise ValueError('Check Numba runtime')
    corpus=load_raw_dataset(Path('data/porto_1m'))
    norm=IsotropicNormalizer.fit_on_train(corpus,(0,TRAIN))
    xy,offsets=corpus.slice_xy_packed()
    if (len(corpus)!=N or norm.preproc_hash!=HASH or hashlib.sha256(offsets.tobytes()).hexdigest()!=OFFSET_SHA
            or not np.isfinite(xy).all() or np.min(np.diff(offsets))<1 or xy.dtype!=np.float64):
        raise ValueError('Wrong corpus')
    anchors,val=ids()
    db=np.arange(TEST_START,dtype=np.int64)
    args.out.mkdir(exist_ok=False,parents=True)
    for m in METRICS:
        params=(METRIC_NAME_TO_ID[m],*norm.erp_gap)
        compute_query_to_db(xy,offsets,anchors[:2],db[:32],*params)
        times={}; matrices={}
        for name,qids,n in [('train',anchors,TRAIN),('val',val,TEST_START)]:
            start=perf_counter()
            dist=compute_query_to_db(xy,offsets,qids,db[:n],*params)
            times[name]=perf_counter()-start
            if (not np.isfinite(dist).all() or dist.min()<0 or dist.dtype!=np.float32 or
                    np.any(dist[np.arange(len(qids)),qids]!=0)):raise ValueError('Misaligned distance rows')
            if name=='train':
                if not np.array_equal(dist[:,anchors],dist[:,anchors].T):raise ValueError('Asymmetric anchor labels')
                with (args.out/(m+'_anchors.npy')).open('xb') as f:np.save(f,dist,allow_pickle=False)
                matrices['train_sha']=hashlib.sha256(dist.tobytes()).hexdigest()
            else:
                matrices['val_top10']=[top10(row,q).tolist() for row,q in zip(dist,qids)]
            print(m,name,dist.shape,'threads',args.threads,'wall seconds',times[name],flush=True)
            del dist
        report=dict(metric=m,preproc_hash=HASH,offsets_sha=OFFSET_SHA,anchors=anchors.tolist(),train=[0,TRAIN],
                    validation_ids=val.tolist(),validation_gallery=[0,TEST_START],label_wall_s=times,threads=args.threads,
                    policy='Same FP32 cache kernel as benchmark. Training rows include zero diagonal, removed by selector. Validation resolves all ties by ID, excluding self and test.',**matrices)
        with (args.out/(m+'.json')).open('x') as f:json.dump(report,f,allow_nan=False)
    print('LABELS COMPLETE',flush=True)


if __name__=='__main__':main()
