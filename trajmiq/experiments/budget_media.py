#!/usr/bin/env python3
"""Matched raw-query requests in RAM vs direct NVMe at five operating points.

Run from the repository root with --metric ... --out ... . Reuses the original 25-query
storage sample, validates every shortlist and result against budget_latency,
and charges direct read dispatch and gathering to the timed path, not setup.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier
from time import perf_counter_ns
import argparse
import hashlib
import json
import mmap
import os
import random
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
from trajmiq.experiments.budget_latency import req, Packed, SharedScan, lookup_select, np, torch, SEED, Q, K, N
from trajmiq.experiments.nvme_batch import base, concurrent, WORKERS, PAGE, POINT

POINTS=(('shared',250),('joint_opq4',250),('joint_opq4',625),('joint_opq4',750),('joint_opq4',875))


def benchmark(metric,stack):
    threads=req.single_thread_cpu()
    blocks,_,info=base.workload(None,metric,25)
    qids=[x[1] for x in blocks]
    src=Path(f'results/trajmiq_r4/cost_{metric}.json')
    prior=json.loads(src.read_text())
    reference={r['qid']:r['methods'] for r in prior['rows'] if r['repeat']==1}
    corpus,norm,raw,truth,_=req.load_corpus(metric,Q)
    model,psi,_=req.load_model('shared',norm)
    w=model.gates.get_effective_channel_weights(metric).numpy().ravel()
    indexes={'shared':SharedScan(w,psi,np.ones_like(w)), 'joint_opq4':Packed(psi*w,np.flatnonzero(w>0),True)}
    if any(hashlib.sha256(idx.codes).hexdigest()!=prior['code_sha256'][k] for k,idx in indexes.items()):
        raise ValueError('Index changed')
    fd,offsets,_,_,storage=base.prepare(Path('results/trajmiq_ssd/porto.xy64'),False,stack,info,set(qids),qids)
    if not np.array_equal(offsets,raw[-1]) or storage['page_bytes']!=4096:
        raise ValueError('Wrong offsets or alignment')
    extent=base.round_up(PAGE-1+int(np.diff(offsets).max())*POINT)
    if extent*len(qids)*sum(n for _,n in POINTS)>1<<30: raise ValueError('Per-measure direct traffic cap exceeded')
    readers=[]
    for _ in range(WORKERS):
        scratch=stack.enter_context(mmap.mmap(-1,extent))
        buffer=stack.enter_context(memoryview(scratch));buffer[:]=bytes(extent)
        readers.append(base.Direct(fd,buffer))
    pool=stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
    barrier=Barrier(WORKERS,timeout=20)
    futures=[pool.submit(barrier.wait) for _ in readers]
    for f in futures:f.result()

    def request(q,key,n,mode):
        db=indexes[key]
        t0=perf_counter_ns()
        trip=corpus.get_traj(q)
        z=req.encode(model,req.e2e.preprocess(trip,norm,model),None)
        if key=='shared':
            dif=z.reshape(16,1,8)-db.centers
            lut=np.sum(db.w2*dif**2,axis=-1)[None,:,:]
        else:lut=db.lookup(z*w)
        ids=lookup_select(db.codes,lut,q,n)[0]
        t1=perf_counter_ns()
        xy=np.ascontiguousarray(trip[:,:2],dtype=np.float64)
        if mode=='direct':
            meta,_,dist,top=concurrent(pool,readers,xy,ids,offsets,raw[:3])
        else:
            dist=req.e2e.exact_distances(xy,ids,q,*raw)
            top=ids[np.lexsort((ids,dist))[:K]].tolist()
        t2=perf_counter_ns()
        if q in ids or len(set(ids))!=n or len(dist)!=n:raise ValueError('Invalid candidates')
        return dict(top=top, hits=len(set(top).intersection(truth[q-(N-Q)])) if q>=N-Q else None,
                    candidates_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),distances_sha256=hashlib.sha256(dist.tobytes()).hexdigest(),
                    total_ms=(t2-t0)/1e6, refine_ms=(t2-t1)/1e6, workers=meta['workers_used'] if mode=='direct' else 0)

    # JIT on a non-test trip with no NVMe prefetch of the test lists.
    for key,n in POINTS:request(0,key,n,'ram')
    warm_xy=np.ascontiguousarray(raw[-2][:int(offsets[2])],dtype=np.float64).copy()
    base.distances(np.ascontiguousarray(corpus.get_traj(0)[:,:2],dtype=np.float64),warm_xy,offsets[:3].copy(),*raw[:3])
    rng=random.Random(SEED);order=qids.copy();rng.shuffle(order)
    arms=[(k,n,mode) for k,n in POINTS for mode in ('ram','direct')]
    before=base.read_bytes();rows=[]
    for q in order:
        rng.shuffle(arms);values={}
        for key,n,mode in arms:
            label=f'{key}_{n}'
            obs=request(q,key,n,mode)
            expected=reference[q][label]
            if any(obs[k]!=expected[k] for k in ('hits','candidates_sha256','top')):raise ValueError('Prior request mismatch')
            values.setdefault(label,{})[mode]=obs
        for pair in values.values():
            if pair['ram']['distances_sha256']!=pair['direct']['distances_sha256']:raise ValueError('FP64 mismatch')
        rows.append(dict(qid=q,order=list(arms),methods=values))
    calls=sum(r.calls for r in readers);traffic=sum(r.nbytes for r in readers);io=base.read_bytes()-before
    if calls!=len(qids)*sum(n for _,n in POINTS) or io<traffic:raise ValueError('Direct traffic mismatch')
    return dict(metric=metric,threads=threads,io_workers=WORKERS,query_ids=qids,storage=storage,seed=SEED,
                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),direct_bytes=traffic,task_read_bytes=io,
                calls=calls,rows=rows,scope='Each timed call starts at raw query and includes encoding, lookup, scan, top C, RAM or direct NVMe reads, FP64 rerank and sorted top ten. One random interleaving per original storage-sample trip. Pool startup, warmup and verification excluded. Backing file reused. Both paths present for checking; not an RSS measurement.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metric',choices=req.METRIC_NAMES,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if os.path.lexists(args.out):ap.error('Output must not exist')
    with ExitStack() as stack,torch.no_grad():result=benchmark(args.metric,stack)
    payload=json.dumps(result,allow_nan=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(payload)
    print('MEDIA COMPLETE',args.metric,result['calls'],result['direct_bytes'],flush=True)
