#!/usr/bin/env python3
"""Matched 16 B/trip Porto-1M budget, joint and specialist encoder controls.

Each method gets a fresh raw query. Four 4-byte indexes versus one 16-byte index.
Use only train IDs for OPQ rotations and PQ codebooks. No ANN indexes on GPU.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import torch
import faiss
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.refine_1m import SharedScan, N, Q, TRAIN, C, K, SEED
from trajmiq.experiments.equal_budget import lookup_select


class Packed:
    """Compact the gated vector first; plain PQ uses ragged widths, OPQ minimal padding."""
    def __init__(self, points, active, opq):
        self.active=active
        self.groups=np.array_split(active,4)
        self.rot=None
        self.books=[]
        self.widths=[len(g) for g in self.groups]
        self.offsets=np.cumsum([0]+self.widths)
        self.codes=np.empty((N,4),dtype=np.uint8)
        self.padded=(-len(active))%4 if opq else 0
        t=perf_counter()
        x=np.ascontiguousarray(points[:,active],dtype=np.float32)
        if opq:
            if self.padded:x=np.pad(x,((0,0),(0,self.padded)))
            d=x.shape[1]
            rot=faiss.OPQMatrix(d,4);rot.niter=20
            aux=faiss.ProductQuantizer(d,4,8);aux.cp.seed=SEED;rot.pq=aux
            rot.train(x[:TRAIN]);self.rot=rot;self.aux=aux
            x=np.ascontiguousarray(rot.apply_py(x))
            self.offsets=np.arange(5)*(d//4)
            if not np.allclose(np.linalg.norm(points[:1000],axis=1),np.linalg.norm(x[:1000],axis=1),rtol=1e-4,atol=1e-5):
                raise ValueError('Non-isometric rotation')
        used=[]
        for i,(start,end) in enumerate(zip(self.offsets,self.offsets[1:])):
            y=np.ascontiguousarray(x[:,start:end]);pq=faiss.IndexPQ(y.shape[1],1,8)
            cp=pq.pq.cp;cp.seed=SEED;cp.niter=25;cp.nredo=1;pq.pq.cp=cp
            pq.train(y[:TRAIN]);self.codes[:,i]=pq.sa_encode(y).ravel()
            self.books.append(faiss.vector_to_array(pq.pq.centroids).reshape(256,-1))
            used.append(int(len(np.unique(self.codes[:TRAIN,i]))))
        assert min(used)>1 and self.codes.nbytes==N*4 and all(np.isfinite(v).all() for v in self.books)
        self.meta=dict(active=active.tolist(),widths=self.widths,padding=self.padded,used_centroids=used,
                       bytes_codes=int(self.codes.nbytes),bytes_centroids=sum(x.nbytes for x in self.books),
                       bytes_rotation=int(self.offsets[-1]**2)*4 if opq else 0,build_s=perf_counter()-t)

    def lookup(self, z):
        z=z[self.active]
        if self.rot is not None:
            if self.padded:z=np.pad(z,(0,self.padded))
            z=self.rot.apply_py(z[None,:])[0]
        lut=np.empty((1,4,256),dtype=np.float32)
        for i,book in enumerate(self.books):
            piece=z[self.offsets[i]:self.offsets[i+1]]
            lut[0,i]=np.sum((piece-book)**2,axis=1)
        return lut


def run(metric,queries,repeats):
    threads=req.single_thread_cpu()
    corpus,norm,raw,truth,_=req.load_corpus(metric,queries)
    shared,psi,inf=req.load_model('shared',norm)
    specialist,vectors,sp=req.load_model(metric,norm)
    qids=list(range(N-queries,N)); check={}
    for model,gate,arr,key in [(shared,None,psi,'shared'),(specialist,metric,vectors,'specialist')]:
        check[key]=req.verify_vectors(corpus,norm,model,gate,arr,qids[0])
    w=shared.gates.get_effective_channel_weights(metric).numpy().ravel()
    wsp=specialist.gates.get_effective_channel_weights(metric).numpy().ravel()
    active=np.flatnonzero(w>0)
    assert len(active)=={'hausdorff':64,'dtw':127,'frechet':128,'erp':128}[metric]
    assert np.array_equal(active,np.flatnonzero(wsp>0)) and not np.any(vectors[:,wsp==0])
    index=SharedScan(w,psi,np.ones_like(w))
    cases={'shared':(shared,None,index)}
    meta={'shared':dict(code_sha256=hashlib.sha256(index.codes).hexdigest(),bytes_codes=index.codes.nbytes,
                        bytes_centroids=index.centers.nbytes,build_s=index.trained_sec+index.add_sec)}
    for name,model,gate,space in [('joint',shared,None,psi*w),('specialist',specialist,metric,vectors)]:
        for use_rotation in (False,True):
            key=name+('_opq4' if use_rotation else '_pq4')
            print('Fitting',metric,key,'on',TRAIN,'vectors',flush=True)
            small=Packed(space,active,use_rotation);cases[key]=(model,gate,small);meta[key]=small.meta
    def request(qid,which,refine):
        model,gate,idx=cases[which]
        begin=perf_counter_ns()
        trip=corpus.get_traj(qid);batch=req.e2e.preprocess(trip,norm,model)
        z=req.encode(model,batch,gate)
        if idx is index:
            diff=z.reshape(16,1,8)-index.centers
            lut=np.sum(index.w2*diff**2,axis=-1)[None,:,:]
        else:
            lut=idx.lookup(z*w if gate is None else z)
        ids=lookup_select(idx.codes,lut,qid,C if refine else K)[0]
        if refine:
            dist=req.e2e.exact_distances(np.ascontiguousarray(trip[:,:2],dtype=np.float64),ids,qid,*raw)
            answers=ids[np.lexsort((ids,dist))[:K]]
        else:answers=ids
        elapsed=(perf_counter_ns()-begin)/1e6
        if qid in ids or len(np.unique(ids))!=len(ids):raise RuntimeError('Invalid shortlist')
        return answers,elapsed,ids
    arms=[(name,flag) for name in cases for flag in (False,True)]
    for q in (0,1):
        for name,flag in arms:request(q,name,flag)
    rng=np.random.default_rng(SEED);ids_order=[];rows={k:[] for k in arms}
    for _ in range(repeats):
        for q in rng.permutation(qids).tolist():
            ids_order.append(q);rng.shuffle(arms)
            for k in arms:
                ans,ms,ids=request(q,*k)
                hits=len(set(ans).intersection(truth[q-qids[0]]))/K
                rows[k].append((hits,ms,ans.tolist(),ids.tolist()))
    metrics={}
    for (name,refine),values in rows.items():
        h,ms,ans,ids=zip(*values);key=name+('_refine' if refine else '_scan')
        stats=dict(HR10=float(np.mean(h)),mean_ms=float(np.mean(ms)),p95_ms=float(np.percentile(ms,95)),
                   hits=h,latencies_ms=ms,top10_ids=ans)
        if refine:stats['candidates']=ids
        metrics[key]=stats
        print(metric,key,stats['HR10'],stats['mean_ms'],flush=True)
    return dict(threads=threads,metric=metric,fit=[0,TRAIN],n_db=N,seed=SEED,repeats=repeats,
                query_ids=qids,paired_order=ids_order,truth=truth.tolist(),validation=check,
                shared=inf,specialist=sp,build=meta,methods=metrics,
                protocol='Matched 16 B total. Same full ADC scan kernel. CPU raw input through top10, memory resident, 250 exact non-self candidates for refined calls. Warm. No training or I/O in latencies.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metric',required=True,choices=req.METRIC_NAMES)
    ap.add_argument('--queries',type=int,default=200);ap.add_argument('--repeats',type=int,default=2)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if args.out.exists() or not (0<args.queries<=Q and 0<args.repeats<=5):ap.error('Invalid request or output exists')
    with torch.no_grad():data=run(args.metric,args.queries,args.repeats)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:json.dump(data,f,allow_nan=False)
    print('COMPLETE',args.out)
