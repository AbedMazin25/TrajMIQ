#!/usr/bin/env python3
"""Matched Porto-1M landmark, TrajMIQ and joint OPQ4 single-measure requests.

From the repository root: python3 -m trajmiq.experiments.landmark_requests --mode ram --out results/trajmiq_r5/ram
Then --mode nvme with a new output. Each mode freezes policies using only validation
queries, then measures a descriptive grid and reports performance at the frozen depths.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import mmap
import os
from pathlib import Path
import random
import sys
from threading import Barrier
from time import perf_counter_ns

os.environ['CUDA_VISIBLE_DEVICES']=''
for var in ('OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments.landmark_million import labels,compact,check,MEASURES,TRAIN,N,START,np,torch
from trajmiq.experiments.equal_1m import req,SharedScan,Packed,lookup_select
from trajmiq.experiments.refine_1m import load_gt
from trajmiq.experiments.nvme_batch import concurrent,base,WORKERS,PAGE,POINT

ROOT=Path('results/trajmiq_r5')
METHODS=('landmarks','shared','joint_opq4')
DEPTHS=(0,20,50,100,250,375,500,625,750,875,1000)
TARGETS=(10,15,20,25,30,40)
SEED=2021


def save(path,data):
    payload=json.dumps(data,allow_nan=False)
    with path.open('x') as f:f.write(payload+'\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    result={}
    for name in METHODS:
        result[name]={}
        for depth in DEPTHS:
            r=[v for v in rows if v['method']==name and v['depth']==depth]
            by={m:float(np.mean([x['hits'] for x in r if x['metric']==m]))/10 for m in MEASURES}
            values={k:float(np.mean([x[k] for x in r])) for k in ('total_ms','encode_ms','refine_ms','direct_bytes')}
            values.update(p95_ms=float(np.percentile([x['total_ms'] for x in r],95)),n=len(r),
                          macro=float(np.mean(list(by.values()))),by_metric=by)
            result[name][depth]=values
    return result


def choose(summary):
    # A single depth per method, mode and target for ALL three measures.
    out={}
    for name,grid in summary.items():
        out[name]={}
        for target in TARGETS:
            valid=[c for c in DEPTHS if grid[c]['total_ms']<=target]
            out[name][target]=max(valid,key=lambda c:(grid[c]['macro'],-c)) if valid else None
    return out


class Bench:
    def __init__(self,mode,stack):
        self.mode=mode
        self.threads=req.single_thread_cpu()
        self.corpus=corpus=lm.load_raw_dataset(Path('data/porto_1m'))
        norm=lm.IsotropicNormalizer.fit_on_train(corpus,(0,TRAIN));self.norm=norm
        self.xy,self.offsets=corpus.slice_xy_packed()
        check(len(corpus)==N and norm.preproc_hash==labels.HASH and compact.digest(self.offsets)==labels.OFFSET_SHA,'Wrong inputs')
        fit_path=ROOT/'landmark_fit/fit.json';fit=json.loads(fit_path.read_text())
        self.fit_sha=hashlib.sha256(fit_path.read_bytes()).hexdigest()
        self.codes=np.load(ROOT/'landmark_fit/codes.npy',allow_pickle=False)
        selected=fit['candidates'][fit['source']]
        self.pivots=np.array(selected['pivots'],np.float32);self.books=np.array(fit['books'],np.float32)
        check(self.codes.shape==(N,16) and self.codes.dtype==np.uint8 and self.books.shape==(16,256)
              and fit['code_sha']==compact.digest(self.codes) and selected['books_sha']==compact.digest(self.books)
              and fit['train']==[0,TRAIN] and fit['validation_gallery']==[0,START]
              and fit['validation_ids']==labels.ids()[1].tolist() and fit['source']==max(MEASURES,key=lambda m:fit['candidates'][m]['macro']),
              'Invalid landmark fit')
        self.fit=fit
        self.model,psi,self.model_info=req.load_model('shared',norm)
        self.weights={};self.opq={};self.db_hashes={'landmarks':fit['code_sha']}
        for m in MEASURES:
            prior=json.loads(Path(f'results/trajmiq_r4/prefix_{m}.json').read_text())['code_sha256']
            w=self.model.gates.get_effective_channel_weights(m).numpy().ravel();self.weights[m]=w
            if not hasattr(self,'shared'):
                self.shared=SharedScan(w,psi,np.ones_like(w));self.db_hashes['shared']=compact.digest(self.shared.codes)
            self.opq[m]=Packed(psi*w,np.flatnonzero(w>0),True)
            self.db_hashes[m]=compact.digest(self.opq[m].codes)
            check(prior['shared']==self.db_hashes['shared'] and prior['joint_opq4']==self.db_hashes[m],'Prior index mismatch')
        self.pool=None;self.readers=[];self.storage=None
        if mode=='nvme':
            info={'preproc_hash':norm.preproc_hash,'erp_gap':list(norm.erp_gap)}
            fd,offsets,_,_,self.storage=base.prepare(Path('results/trajmiq_ssd/porto.xy64'),False,stack,info,{0},[0])
            check(np.array_equal(offsets,self.offsets),'Offsets changed')
            extent=base.round_up(PAGE-1+int(np.diff(offsets).max())*POINT)
            check(extent*sum(DEPTHS)*len(MEASURES)*len(METHODS)*50 < 26*(1<<30),'Direct replay size cap')
            for _ in range(WORKERS):
                scratch=stack.enter_context(mmap.mmap(-1,extent));buf=stack.enter_context(memoryview(scratch));buf[:]=bytes(extent)
                self.readers.append(base.Direct(fd,buf))
            self.pool=stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
            barrier=Barrier(WORKERS,timeout=20);tasks=[self.pool.submit(barrier.wait) for _ in self.readers]
            for t in tasks:t.result()
        self.params={m:(lm.labels.METRIC_NAME_TO_ID[m],*norm.erp_gap) for m in MEASURES}
        # Compile all paths on training examples; use no held-out queries for warmup.
        for m in MEASURES:
            for method in METHODS:
                for depth in (0,20):self.request(0,m,method,depth,START)
        self.counters()

    def counters(self):
        return (sum(x.calls for x in self.readers),sum(x.nbytes for x in self.readers))

    def request(self,q,m,method,depth,n):
        calls0,bytes0=self.counters()
        k=depth or 10
        params=self.params[m]
        t0=perf_counter_ns()
        trip=self.corpus.get_traj(q)
        if method=='landmarks':
            z=lm.encode_query(trip,self.pivots)
        else:
            z=req.encode(self.model,req.e2e.preprocess(trip,self.norm,self.model),None)
        t1=perf_counter_ns()
        if method=='landmarks':
            ids=lm.rank(self.codes[:n],*lm.lookup(z,self.books),m!='hausdorff',q,k)
        else:
            w=self.weights[m]
            if method=='shared':
                delta=z.reshape(16,1,8)-self.shared.centers
                lut=np.sum(w.reshape(16,1,8)**2*delta**2,axis=-1)[None,:,:]
                db=self.shared
            else:
                db=self.opq[m];lut=db.lookup(z*w)
            ids=lookup_select(db.codes[:n],lut,q,k)[0]
        t2=perf_counter_ns()
        if depth:
            xy=np.ascontiguousarray(trip[:,:2],dtype=np.float64)
            if self.pool is None:
                dist=req.e2e.exact_distances(xy,ids,q,*params,self.xy,self.offsets)
                top=ids[np.lexsort((ids,dist))[:10]].tolist()
            else:
                meta,_,dist,top=concurrent(self.pool,self.readers,xy,ids,self.offsets,params)
        else:top=ids.tolist()
        t3=perf_counter_ns()
        calls,traffic=self.counters()
        check(calls-calls0==(depth if self.pool else 0) and len(ids)==len(set(ids))==k and
              q not in ids and ids.min()>=0 and ids.max()<n and len(set(top))==10,'Invalid request or traffic')
        return ids,dict(qid=q,metric=m,method=method,depth=depth,top=top,
                        total_ms=(t3-t0)/1e6,encode_ms=(t1-t0)/1e6,scan_ms=(t2-t1)/1e6,refine_ms=(t3-t2)/1e6,
                        direct_bytes=traffic-bytes0,candidates_sha=compact.digest(ids),
                        distance_sha=compact.digest(dist) if depth else None)

    def run(self,validation):
        n=START if validation else N
        if validation:
            qids=self.fit['validation_ids']
            truth={m:dict(zip(qids,json.loads((ROOT/f'labels/{m}.json').read_text())['val_top10'])) for m in MEASURES}
            if self.pool:qids=qids[:25]
        else:
            qids=list(range(START,N))
            truth={m:dict(zip(qids,load_gt(Path(f'data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy')).tolist())) for m in MEASURES}
            if self.pool:
                samples=[sorted({x['query_id'] for x in json.loads(Path(f'results/trajmiq_r3/ssd_{m}.json').read_text())['paired_order']}) for m in MEASURES]
                check(len(samples[0])==25 and samples[0]==samples[1]==samples[2],'Storage IDs changed')
                qids=samples[0]
        rng=random.Random(SEED+int(not validation));order=list(qids);rng.shuffle(order)
        old={};ref={}
        if not validation:
            for m in MEASURES:
                d=json.loads(Path(f'results/trajmiq_r3/equal1m_{m}.json').read_text())
                check(d['shared']==self.model_info,'Changed model')
                old[m]={q:i for i,q in enumerate(d['paired_order'][:200])};ref[m]=d['methods']
        rows=[]; overlap={};before=base.read_bytes() if self.pool else 0
        for i,q in enumerate(order):
            overlap[q]=len(set(truth['dtw'][q]).intersection(truth['frechet'][q]))
            arms=[(m,a,c) for m in MEASURES for a in METHODS for c in DEPTHS];rng.shuffle(arms)
            lists={}
            for m,a,c in arms:
                ids,r=self.request(q,m,a,c,n)
                lists[m,a,c]=ids
                gt=truth[m][q]
                r['hits']=len(set(r['top']).intersection(gt));r['covered']=len(set(ids).intersection(gt))
                if not validation and c==250 and a!='landmarks':
                    saved=ref[m][a+'_refine'];j=old[m][q]
                    check(r['top']==saved['top10_ids'][j] and ids.tolist()==saved['candidates'][j], 'C250 mismatch')
                if validation and c==0 and a=='landmarks':
                    check(r['hits']==self.fit['candidates'][self.fit['source']]['hits'][m][self.fit['validation_ids'].index(q)], 'Validation mismatch')
                rows.append(r)
            for (m,a,c),ids in lists.items():
                check(np.array_equal(ids,lists[m,a,max(DEPTHS)][:len(ids)]),'Candidate prefixes do not match')
            check(np.array_equal(lists['dtw','landmarks',1000],lists['frechet','landmarks',1000]),'Landmark ranking differs')
            if (i+1)%20==0:print('validation' if validation else 'test',i+1,'/',len(qids),flush=True)
        traffic=sum(x['direct_bytes'] for x in rows)
        accounted=base.read_bytes()-before if self.pool else 0
        check(accounted>=traffic and (not self.pool or traffic>0),'Unsubstantiated direct reads')
        return dict(query_ids=qids,gt={m:[truth[m][q] for q in qids] for m in MEASURES},overlap=overlap,
                    gallery=[0,n],rows=rows,summary=summarize(rows),direct_bytes=traffic,read_bytes=accounted)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=('ram','nvme'),required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if os.path.lexists(args.out):ap.error('Use a new output folder')
    with ExitStack() as stack:
        b=Bench(args.mode,stack)
        args.out.mkdir(parents=True,exist_ok=False)
        metadata=dict(mode=args.mode,threads=b.threads,io_workers=WORKERS if b.pool else 0,
                      fit_sha=b.fit_sha,code_sha=b.db_hashes,seed=SEED,depths=DEPTHS,targets_ms=TARGETS,storage=b.storage,
                      scope='All means use the same three measures. Independent fresh raw CPU requests in shuffled order. C0 returns the first 10 without reranking. Whole includes query preparation, encoding, ranking, optional fetch and exact refinement. No network, loading, verification or pool startup. Encode includes input preparation. RAM or one aligned direct read per candidate via eight workers. No cache flushing; device load uncontrolled. Validation IDs from [50000,51000) search first 999800 rows; no test access for policy selection.')
        validation=b.run(True)
        policy=choose(validation['summary'])
        digest=save(args.out/'validation.json',dict(metadata=metadata,policy=policy,**validation))
        print('POLICY FROZEN',args.mode,policy,flush=True)
        test=b.run(False)
        if b.pool:
            ram=json.loads((ROOT/'ram/test.json').read_text())
            by={(v['qid'],v['method'],v['metric'],v['depth']):v for v in ram['rows']}
            for x in test['rows']:
                y=by[x['qid'],x['method'],x['metric'],x['depth']]
                check(all(x[k]==y[k] for k in ('top','candidates_sha','hits','distance_sha')), 'Direct replay differs from RAM')
        save(args.out/'test.json',dict(metadata=metadata,policy=policy,validation_sha=digest,**test))
        for method in METHODS:
            print(method,[(n,round(x['macro']*100,2),round(x['total_ms'],2)) for n,x in test['summary'][method].items()],flush=True)
        print('REQUESTS COMPLETE',args.mode,flush=True)


if __name__=='__main__':
    with torch.no_grad():main()
