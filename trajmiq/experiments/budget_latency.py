#!/usr/bin/env python3
"""Porto-1M: how much refinement can the faster four-byte scan buy?

Use the fixed joint encoder, pooled code budget and raw-query paths of
equal_1m. Fresh searches at each depth, not estimated time or recall.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
from trajmiq.experiments.equal_1m import Packed,SharedScan,req,N,Q,K,C,SEED,lookup_select,np,torch

DEPTHS=(250,500,625,750,875,1000,1500,2000)


def run(metric):
    threads=req.single_thread_cpu()
    prev_path=Path(f'results/trajmiq_r3/equal1m_{metric}.json')
    prev=json.loads(prev_path.read_text())
    prefix=json.loads(Path(f'results/trajmiq_r4/prefix_{metric}.json').read_text())
    corpus,norm,raw,truth,_=req.load_corpus(metric,Q)
    model,psi,info=req.load_model('shared',norm)
    qids=list(range(N-Q,N))
    if not (prev['shared']==info and prev['truth']==truth.tolist() and prev['query_ids']==qids and
            prefix['previous_sha256']==hashlib.sha256(prev_path.read_bytes()).hexdigest()):
        raise ValueError('Matched-run inputs differ')
    w=model.gates.get_effective_channel_weights(metric).numpy().ravel()
    shared=SharedScan(w,psi,np.ones_like(w))
    opq=Packed(psi*w,np.flatnonzero(w>0),True)
    idx={'shared':shared,'joint_opq4':opq}
    digests={k:hashlib.sha256(v.codes).hexdigest() for k,v in idx.items()}
    if not all(digests[k]==prefix['code_sha256'][k] for k in idx):raise ValueError('Code array differs')
    arms=[('shared',C)]+[('joint_opq4',n) for n in DEPTHS]
    order={q:i for i,q in enumerate(prev['paired_order'][:Q])}

    def request(qid,key,n):
        db=idx[key]
        t0=perf_counter_ns()
        trip=corpus.get_traj(qid)
        z=req.encode(model,req.e2e.preprocess(trip,norm,model),None)
        if db is shared:
            diff=z.reshape(16,1,8)-shared.centers
            lut=np.sum(shared.w2*diff**2,axis=-1)[None,:,:]
        else:lut=opq.lookup(z*w)
        ids=lookup_select(db.codes,lut,qid,n)[0]
        t1=perf_counter_ns()
        d=req.e2e.exact_distances(np.ascontiguousarray(trip[:,:2],dtype=np.float64),ids,qid,*raw)
        top=ids[np.lexsort((ids,d))[:K]]
        t2=perf_counter_ns()
        if len(set(ids))!=n or len(d)!=n or qid in ids:raise ValueError('Bad candidate IDs')
        return ids,top,(t2-t0)/1e6,(t2-t1)/1e6

    for q in (0,1):
        for a in arms:request(q,*a)
    rows=[];rng=np.random.default_rng(SEED)
    for rep in (1,2):
        for q in rng.permutation(qids).tolist():
            rng.shuffle(arms)
            results={a:request(q,*a) for a in arms}
            longest=results['joint_opq4',max(DEPTHS)][0]
            block={}
            for (key,n),(ids,top,total,refine) in results.items():
                old=prev['methods'][key+'_refine']
                if ids[:C].tolist()!=old['candidates'][order[q]]:raise ValueError('Different top 250')
                if key=='joint_opq4' and not np.array_equal(ids,longest[:n]):raise ValueError('Not a real prefix')
                if n==C and top.tolist()!=old['top10_ids'][order[q]]:raise ValueError('Different top ten')
                name=f'{key}_{n}'
                block[name]=dict(hits=len(set(top).intersection(truth[q-(N-Q)])),top=top.tolist(),
                                 total_ms=total,refine_ms=refine,candidates_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
            rows.append(dict(repeat=rep,qid=q,methods=block))
        print('Pass finished',metric,rep,flush=True)
    return dict(metric=metric,depths=DEPTHS,query_ids=qids,threads=threads,seed=SEED,
                code_sha256=digests,source_sha256=prefix['previous_sha256'],rows=rows,
                timing='Warm single CPU thread, RAM. Direct whole request from raw trip through encoding, ADC, top-k, exact refinement and ID return. Re-encode at every depth. Two randomized passes. Excludes verification and JIT. One shared code versus four active OPQ codes at 16 B total, same encoder. All ordered top-250 lists and C250 answers verified against original.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metric',choices=req.METRIC_NAMES,required=True)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    if os.path.lexists(args.out):ap.error('Output must not exist')
    with torch.no_grad():result=run(args.metric)
    payload=json.dumps(result,allow_nan=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(payload)
    print('LATENCY SWEEP COMPLETE',args.metric,flush=True)
