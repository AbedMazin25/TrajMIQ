#!/usr/bin/env python3
"""Fit the shared 12-landmark + 4-endpoint byte control on Porto-1M (CPU).

From the repository root: python3 -m trajmiq.experiments.landmark_million --archive ABSOLUTE_PATH
    --labels results/trajmiq_r5/labels --out results/trajmiq_r5/landmark_fit
Only the reviewed selector definitions are used, via the existing adapter.
This is a compressed ranking experiment, not a certified pruning procedure.
"""
from __future__ import annotations
import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
import numba as nb
import numpy as np
import torch
from trajmiq.experiments import lbtrajrep as adapter
from trajmiq.experiments import landmark_budget as compact
from trajmiq.experiments import landmark_labels as labels
from trajmiq.core.preprocess import IsotropicNormalizer,load_raw_dataset

N,TRAIN,START=labels.N,labels.TRAIN,labels.TEST_START
MEASURES=labels.METRICS
ARCHIVE_SHA='edbd647671f1183dce678d29cf7e6c087a7057c2fd0dcffcfe93115b82469cc3'


def check(value,why):
    if not value:raise ValueError(why)


class SelectedRows:
    """Read-only access to exactly the training rows requested by point-hard."""
    shape=(TRAIN,TRAIN)
    def __init__(self,path,m):
        self.record=json.loads((path/f'{m}.json').read_text())
        anchors,val=labels.ids()
        check(self.record['anchors']==anchors.tolist() and self.record['validation_ids']==val.tolist()
              and self.record['metric']==m and self.record['preproc_hash']==labels.HASH
              and self.record['validation_gallery']==[0,START] and self.record['train']==[0,TRAIN], 'Label protocol changed')
        self.array=np.load(path/f'{m}_anchors.npy',mmap_mode='r',allow_pickle=False)
        check(self.array.shape==(512,TRAIN) and self.array.dtype==np.float32
              and compact.digest(self.array)==self.record['train_sha'],'Training rows changed')
        self.lookup={int(q):i for i,q in enumerate(anchors)}
        self.touched=[]

    def __getitem__(self,q):
        self.touched.append(int(q))
        return self.array[self.lookup[int(q)]]


def scalar(train):
    # Same deterministic scalar Lloyd fit as landmark_budget, now with 50K rows.
    check(train.shape==(TRAIN,), 'Wrong scalar training partition')
    x=np.sort(train.astype(np.float64)); centers=np.quantile(x,np.linspace(0,1,256))
    for _ in range(compact.ITERATIONS):
        idx=compact.nearest(x,centers)
        n=np.bincount(idx,minlength=256); total=np.bincount(idx,weights=x,minlength=256)
        nxt=np.divide(total,n,out=centers.copy(),where=n>0);nxt.sort()
        if np.array_equal(nxt,centers):break
        centers=nxt
    return centers.astype(np.float32)


def raw_features(xy,offsets,pivots):
    phi=compact.encode(xy,offsets,pivots)
    ends=np.column_stack((xy[offsets[:-1]],xy[offsets[1:]-1]))
    return np.column_stack((phi,ends))


def quantize(x,books):
    codes=np.empty((len(x),16),dtype=np.uint8)
    for j in range(16):codes[:,j]=compact.nearest(x[:,j],books[j])
    return codes


@nb.njit(fastmath=False)
def rank(codes,land,endpoint,ordered,qid,depth):
    # As in TrajMIQ, process ascending ID, retaining the lower ID on a cutoff tie.
    heap=[(np.float32(-np.inf),np.int64(-1)) for _ in range(depth)]
    for i in range(len(codes)):
        if i==qid:continue
        d=np.float32(0.)
        for j in range(12):d=max(d,land[j,codes[i,j]])
        if ordered:
            first=endpoint[0,codes[i,12]]+endpoint[1,codes[i,13]]
            last=endpoint[2,codes[i,14]]+endpoint[3,codes[i,15]]
            d=max(d,np.float32(np.sqrt(max(first,last))))
        if d < -heap[0][0]:heapq.heapreplace(heap,(-d,-i))
    out=np.empty(depth,np.int64)
    for j in range(depth-1,-1,-1):out[j]=-heapq.heappop(heap)[1]
    return out


def encode_query(trip,pivots):
    xy=np.ascontiguousarray(trip[:,:2],dtype=np.float32)
    return raw_features(xy,np.array([0,len(xy)],np.int64),pivots)[0]


def lookup(x,books):
    return (np.abs(books[:12]-x[:12,None]),(books[12:].astype(np.float64)-x[12:,None].astype(np.float64))**2)


def build(xy,off,pivots):
    start=perf_counter();x=raw_features(xy,off,pivots); encoded=perf_counter()
    books=np.stack([scalar(col[:TRAIN]) for col in x.T]); fitted=perf_counter()
    codes=quantize(x,books);end=perf_counter()
    check(codes.nbytes==len(x)*16 and books.nbytes==16384 and pivots.nbytes==96 and np.isfinite(books).all(), 'Storage mismatch')
    return x,books,codes,dict(encode_s=encoded-start,fit_s=fitted-encoded,pack_s=end-fitted)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True);ap.add_argument('--labels',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if os.path.lexists(args.out):ap.error('Require fresh output')
    check(args.archive.is_absolute() and args.archive.stat().st_size<16_000_000 and
          hashlib.sha256(args.archive.read_bytes()).hexdigest()==ARCHIVE_SHA, 'Unreviewed selector')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);nb.set_num_threads(1)
    lib=adapter.upstream(args.archive)
    corpus=load_raw_dataset(Path('data/porto_1m'))
    norm=IsotropicNormalizer.fit_on_train(corpus,(0,TRAIN));off=corpus.offsets
    check(len(corpus)==N and norm.preproc_hash==labels.HASH and compact.digest(off)==labels.OFFSET_SHA,'Wrong corpus')
    xy=np.ascontiguousarray(corpus.flat_xyt[:,:2],dtype=np.float32)
    check(np.isfinite(xy).all() and np.all(np.diff(off)>0),'Invalid coordinates')
    training={m:SelectedRows(args.labels,m) for m in MEASURES};anchors,val=labels.ids()
    truths={m:np.array(training[m].record['val_top10']) for m in MEASURES}
    for v in truths.values():check(v.shape==(64,10) and (v>=0).all() and (v<START).all() and (v!=val[:,None]).all(),'Wrong val truth')
    # Warm numerical kernels once. No test labels are read by this program.
    compact.encode(xy[:3],np.array([0,3],np.int64),xy[:1])
    rank(np.zeros((10,16),np.uint8),np.zeros((12,256),np.float32),np.zeros((4,256),np.float64),True,11,5)
    start=perf_counter()
    trips=[xy[off[i]:off[i+1]].astype(np.float64) for i in range(TRAIN)]
    pool=lib.build_point_pool(trips,per_traj=16,seed=adapter.SEED,include_start_end=True)
    pool_s=perf_counter()-start
    reports={};choices={}; args.out.mkdir(parents=True,exist_ok=False)
    for source in MEASURES:
        print('Fitting pivot set',source,flush=True)
        torch.manual_seed(adapter.SEED);np.random.seed(adapter.SEED)
        t=perf_counter()
        pivots=lib.select_points_hard_greedy_fast_mac(trips,training[source],pool,K=12,seed=adapter.SEED,
            pool_cand=512,anchors=512,hard_k=50,pairs_per_anchor=5,traj_subsample=0,stack_mode='bucket',
            cand_eval_bs=128,device='cpu')
        select=perf_counter()-t
        check(training[source].touched==anchors.tolist(),'Selector accessed non-matching training IDs')
        check(pivots.dtype==np.float32 and pivots.shape==(12,2) and len(np.unique(pivots,axis=0))==12,'Bad pivot set')
        check(np.isin(np.ascontiguousarray(pivots).view(np.uint64),xy[:off[TRAIN]].view(np.uint64)).all(),'Pivot outside train')
        x,books,codes,timing=build(xy[:off[START]],off[:START+1],pivots)
        validation={m:[] for m in MEASURES}
        t=perf_counter()
        for pos,q in enumerate(val):
            luts=lookup(x[q],books)
            both=[rank(codes,*luts,flag,q,10) for flag in (False,True)]
            for m in MEASURES:
                top=both[int(m!='hausdorff')]
                validation[m].append(len(set(top).intersection(truths[m][pos])))
        validate=perf_counter()-t
        # Independent explicit decoded-score check, including endpoint norms and boundary ties.
        for q in val[:2]:
            check(np.array_equal(encode_query(corpus.get_traj(q),pivots),x[q]),'Single-trip feature mismatch')
            for flag in (False,True):
                direct=compact.scan(x[:,:12],x[:,12:].astype(np.float64),codes,books,flag,int(q),int(q+1),START)[0]
                expect=adapter.top(direct,int(q),1000)
                check(np.array_equal(expect,rank(codes,*lookup(x[q],books),flag,q,1000)),'Independent ranking mismatch')
        hits=sum(sum(v) for v in validation.values());choices[source]=hits
        reports[source]=dict(pivots=pivots.tolist(),selector_s=select,validation_build=timing,validation_s=validate,
                             hits=validation,macro=hits/(len(val)*30),books_sha=compact.digest(books),
                             code_sha=compact.digest(codes),training_rows=len(training[source].touched))
        print(source,'selector_s',select,'validation',reports[source]['macro'],flush=True)
    winner=max(MEASURES,key=choices.get);selected=reports[winner]
    pivots=np.array(selected['pivots'],np.float32)
    x,books,codes,build_times=build(xy,off,pivots)
    check(compact.digest(books)==selected['books_sha'] and compact.digest(codes[:START])==selected['code_sha'], 'Unstable deployment fit')
    for q in [0,TRAIN-1,*val[:3],N-1]:
        raw=xy[off[q]:off[q+1]]
        expected=np.linalg.norm(raw[:,None,:]-pivots[None,:,:],axis=-1).min(axis=0)
        check(np.allclose(expected,x[q,:12],rtol=1e-6,atol=1e-9),'Landmark formula')
    with (args.out/'codes.npy').open('xb') as f:np.save(f,codes,allow_pickle=False)
    result=dict(preproc_hash=labels.HASH,offsets_sha=labels.OFFSET_SHA,archive_sha=ARCHIVE_SHA,upstream=adapter.COMMIT,
                train=[0,TRAIN],anchors=anchors.tolist(),validation_ids=val.tolist(),validation_gallery=[0,START],
                point_pool=len(pool),pool_s=pool_s,candidates=reports,source=winner,code_sha=compact.digest(codes),
                books=books.tolist(),build=build_times,storage=dict(codes=codes.nbytes,books=books.nbytes,pivots=pivots.nbytes),
                label_times={m:v.record['label_wall_s'] for m,v in training.items()},
                protocol='CPU adaptation of the public point-hard selector. First 12 greedy steps with all 50K training trips. Only selector-requested exact rows computed (512 x 50000 for each of 3 measures). Same 4 endpoint fields, Lloyd quantization and scores as 10K. Select one set by mean top-10 recall on 64 validation queries before accessing test labels. No certified bound or ERP.')
    with (args.out/'fit.json').open('x') as f:json.dump(result,f,allow_nan=False)
    print('FIT COMPLETE',winner,build_times,flush=True)


if __name__=='__main__':
    with torch.no_grad():main()
