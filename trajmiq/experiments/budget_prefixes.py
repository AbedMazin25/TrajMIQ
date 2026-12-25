#!/usr/bin/env python3
"""Paired shortlist coverage under a fixed model and quantizers on Porto-1M.

From the repository root: python3 -m trajmiq.experiments.budget_prefixes --metric dtw --out results/trajmiq_r4/prefix_dtw.json
Only gallery prefix and its ground truth change. This is not a timing study.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
from trajmiq.experiments.equal_1m import Packed, SharedScan, req, N, TRAIN, Q, K, C, lookup_select, np, torch

SIZES=(10000,50000,100000,500000,N)
DEPTHS=(10,50,250)


def nearest(row,q,n):
    dist=np.asarray(row[:n],dtype=np.float64).copy()
    if not np.isfinite(dist).all() or dist.min()<0:raise ValueError('Invalid cached distances')
    if q<n:dist[q]=np.inf
    threshold=np.partition(dist,K-1)[K-1]
    ids=np.flatnonzero(dist<=threshold)
    return ids[np.lexsort((ids,dist[ids]))[:K]]


def run(metric):
    _=req.single_thread_cpu()
    ref_path=Path('results/trajmiq_r3')/f'equal1m_{metric}.json'
    reference=json.loads(ref_path.read_text())
    corpus,norm,raw,truth,cache=req.load_corpus(metric,Q)
    del raw
    gt=np.load(cache,mmap_mode='r',allow_pickle=False)
    model,psi,info=req.load_model('shared',norm)
    qids=list(range(N-Q,N))
    if not (reference['query_ids']==qids and reference['truth']==truth.tolist() and reference['shared']==info
            and reference['fit']==[0,TRAIN] and reference['metric']==metric and gt.shape==(Q,N)):
        raise ValueError('Protocol differs from matched run')
    w=model.gates.get_effective_channel_weights(metric).numpy().ravel()
    active=np.flatnonzero(w>0)
    if active.tolist()!=reference['build']['joint_pq4']['active']:raise ValueError('Mask differs')
    shared=SharedScan(w,psi,np.ones_like(w))
    indices={'shared':shared}
    weighted=psi*w
    for name,rot in [('joint_pq4',False),('joint_opq4',True)]:
        indices[name]=Packed(weighted,active,rot)
    del weighted
    hashes={name:hashlib.sha256(idx.codes).hexdigest() for name,idx in indices.items()}
    if hashes['shared']!=reference['build']['shared']['code_sha256']:raise ValueError('Different code array')
    rows={n:{k:[] for k in indices} for n in SIZES}
    ranks={q:i for i,q in enumerate(reference['paired_order'][:Q])}
    if sorted(ranks)!=qids:raise ValueError('Misaligned reference')
    for qi,q in enumerate(qids):
        z=req.encode(model,req.e2e.preprocess(corpus.get_traj(q),norm,model),None)
        diff=z.reshape(16,1,8)-shared.centers
        lut={name:(np.sum(shared.w2*diff**2,axis=-1)[None,:,:] if name=='shared' else idx.lookup(z*w))
             for name,idx in indices.items()}
        for n in SIZES:
            actual=nearest(gt[qi],q,n)
            if n==N and not np.array_equal(actual,truth[qi]):raise ValueError('Full GT changed')
            for name,idx in indices.items():
                # lookup_select excludes ID q; q>=n at all smaller sizes.
                ids=lookup_select(idx.codes[:n],lut[name],q,C)[0]
                if q in ids or len(set(ids))!=C or ids.min()<0 or ids.max()>=n:raise ValueError('Invalid list')
                if n==N and ids.tolist()!=reference['methods'][name+'_refine']['candidates'][ranks[q]]:
                    raise ValueError(f'Full 250-candidate order differs: {name} {q}')
                hits=[int(np.isin(ids[:d],actual).sum()) for d in DEPTHS]
                rows[n][name].append(hits)
        if (qi+1)%50==0:print(metric,qi+1,'of',Q,'queries verified',flush=True)
    means={n:{name:(np.mean(v,axis=0)/K).tolist() for name,v in scores.items()} for n,scores in rows.items()}
    return dict(metric=metric,query_ids=qids,fit=[0,TRAIN],preproc_hash=norm.preproc_hash,
                code_sha256=hashes,previous_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                depths=DEPTHS, sizes=SIZES, k=K, per_query_counts=rows, means=means,
                protocol='One four-layer joint encoder. Codebooks/rotations use the full 50K training split once, also for the 10K subset. Gallery prefixes [0,n), exclude self. Exact cached FP32 top-10 recomputed per prefix by distance then ID. Shortlist coverage, no timings. All full prefix lists matched prior ordered C250 lists.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metric',choices=req.METRIC_NAMES,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if os.path.lexists(args.out):ap.error('Require fresh path')
    with torch.no_grad():data=run(args.metric)
    payload=json.dumps(data,allow_nan=False)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(payload)
    print('PREFIX COMPLETE',args.metric,data['means'],flush=True)
