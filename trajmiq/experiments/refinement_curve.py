#!/usr/bin/env python3
"""Shared-code refinement study on frozen 10K checkpoints (one CPU thread).

The accuracy sweep uses the whole 3K test split. An independent sampled timing
sweep actually starts at each raw query and recomputes its candidates for every
budget; no offline prefix or stored GT distance is used to simulate a clock.
"""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns
import numpy as np
import torch
import faiss
import numba as nb
from trajmiq.experiments.shared_controls import setup, ARMS, TRAIN, VAL, N, METRIC_NAMES
from trajmiq.experiments.e2e import preprocess, encode, exact_distances, build_index
from trajmiq.experiments.equal_budget import lookup_select, true_neighbors
from trajmiq.core.eval import encode_trips
from trajmiq.core.constants import METRIC_NAME_TO_ID
from trajmiq.training import load_gt_distance_matrix, prepare_or_load_dataset_cache

BUDGETS=(0,20,50,75,100,150,200,250,500,1000)
TARGETS=(.80,.90,.95,.98)
K=10


def write_once(path, result):
    text=json.dumps(result,allow_nan=False)
    with path.open('x') as f: f.write(text+'\n')


def index_lookups(w2, centers, z):
    delta=z.reshape(-1,16,1,8)-centers[None]
    return np.ascontiguousarray(np.sum(delta*delta*w2,axis=-1,dtype=np.float32))


def counts_at_prefix(x,codes,centers,w2,truth,lo,hi):
    # Return the rank of each true neighbor (sentinel 1001 for misses).
    ranks=[]
    for start in range(lo,hi,48):
        stop=min(start+48,hi)
        lut=index_lookups(w2,centers,x[start:stop])
        ids=lookup_select(codes[:hi],lut,start,max(BUDGETS))
        assert (ids[:,:K]==lookup_select(codes[:hi],lut,start,K)).all()
        assert not (ids==np.arange(start,stop)[:,None]).any()
        assert ids.min()>=0 and ids.max()<hi
        rank=np.full((len(ids),hi),max(BUDGETS)+1,dtype=np.uint16)
        q=np.arange(len(ids))[:,None]
        rank[q,ids]=np.arange(1,ids.shape[1]+1)
        ranks.append(rank[q,truth[start-lo:stop-lo]])
    result=np.concatenate(ranks)
    by_query=np.column_stack([(result<=max(K,b)).sum(1) for b in BUDGETS]) / K
    if (np.diff(by_query,axis=1)<0).any(): raise RuntimeError('Coverage did not increase monotonically')
    return by_query,result


def summarise(val, test):
    out=dict(validation=val.mean(0).tolist(),test=test.mean(0).tolist(),at_target={})
    for t in TARGETS:
        selected=next((i for i,x in enumerate(out['validation']) if x>=t),None)
        # First observed test crossing is descriptive, NOT a validated choice.
        observed=next((b for b,x in zip(BUDGETS,out['test']) if x>=t),None)
        out['at_target'][str(round(100*t))]=dict(observed_test_budget=observed,
            selected_on_validation=BUDGETS[selected] if selected is not None else None,
            test_at_selected=out['test'][selected] if selected is not None else None)
    return out


def load(args):
    meta=json.loads((args.run/'summary.json').read_text())
    protocol=meta['protocol']; arm=protocol['arm']; dataset=protocol['dataset']
    if not (arm in ARMS and protocol['train_end']==TRAIN and protocol['val_end']==VAL):
        raise ValueError('Unexpected checkpoint protocol')
    ckpath=args.run/(args.selection+'.pt')
    saved=torch.load(ckpath,map_location='cpu',weights_only=True)
    if any(saved.get(key)!=protocol.get(key) for key in ('arm','dataset','seed','stage1_sha256','preproc_hash','active')):
        raise ValueError('Checkpoint arm or data mismatch')
    ref=meta['test'][args.selection]
    if saved['selection']!=args.selection or any(saved[k]!=ref['validation'][k] for k in ('epoch','kind')):
        raise ValueError('Mismatched selection record')
    if hashlib.sha256(args.stage1.read_bytes()).hexdigest()!=protocol['stage1_sha256']:
        raise ValueError('Mismatched initialization')
    stage1=torch.load(args.stage1,map_location='cpu',weights_only=False)
    corpus,norm,store,_=prepare_or_load_dataset_cache(dataset,Path('data'),TRAIN)
    if len(corpus)!=N or norm.preproc_hash!=protocol['preproc_hash']:raise ValueError('Wrong collection')
    model=setup(stage1,norm,arm)
    model.load_state_dict(saved['model_state_dict'],strict=True)
    model.eval()
    weights={m:model.gates.get_effective_channel_weights(m).numpy() for m in METRIC_NAMES}
    if {m:int(np.count_nonzero(w)) for m,w in weights.items()}!=protocol['active']:raise ValueError('Mask mismatch')
    return corpus,norm,store,model,weights,protocol,ref


def live(model,corpus,norm,metric,codes,centers,w2,query_ids,truth,xy,offsets,seed):
    mid=METRIC_NAME_TO_ID[metric];gx,gy=norm.erp_gap
    def one(qid,budget):
        t0=perf_counter_ns()
        trip=corpus.get_traj(qid)
        batch=preprocess(trip,norm,model)
        t1=perf_counter_ns()
        z=encode(model,batch)
        t2=perf_counter_ns()
        lut=index_lookups(w2,centers,z)
        t3=perf_counter_ns()
        ids=lookup_select(codes,lut,qid,max(K,budget))[0]
        t4=perf_counter_ns()
        if budget:
            q=np.ascontiguousarray(trip[:,:2],dtype=np.float64)
            distances=exact_distances(q,ids,qid,mid,gx,gy,xy,offsets)
            top=ids[np.lexsort((ids,distances))[:K]]
        else: top=ids
        t5=perf_counter_ns()
        if len(set(top))!=K or qid in ids:raise ValueError('Invalid candidate IDs')
        return [t1-t0,t2-t1,t3-t2,t4-t3,t5-t4 if budget else 0,t5-t0],top
    # Warm JIT and both request paths without accessing a test trip.
    for b in BUDGETS:one(VAL-1,b)
    rng=np.random.default_rng(seed)
    rows={b:[] for b in BUDGETS}
    for index,qid in enumerate(query_ids):
        for b in rng.permutation(BUDGETS).tolist():
            times,top=one(int(qid),b)
            rows[b].append((times,len(set(top).intersection(truth[qid-VAL]))/K))
        if (index+1)%25==0:print('Timed',metric,index+1,'queries per depth',flush=True)
    result={}
    for b,samples in rows.items():
        t,h=zip(*samples);t=np.asarray(t)/1e6
        summary={}
        for j,stage in enumerate(('prepare','encode','lut','select','refine','whole')):
            ms=t[:,j];summary[stage]=dict(mean=float(ms.mean()),p50=float(np.percentile(ms,50)),
                                        p95=float(np.percentile(ms,95)),p99=float(np.percentile(ms,99)))
        result[b]=dict(ms=summary,exact_calls=b*len(samples),raw_latency_ms=t.tolist(),recall=float(np.mean(h)))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--stage1',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--selection',choices=['pq16','refined','fp32'],default='pq16')
    ap.add_argument('--timed',type=int,default=200)
    args=ap.parse_args()
    if not 0<=args.timed<=N-VAL:ap.error('Invalid timing sample size')
    args.out.mkdir(parents=True,exist_ok=False)
    faiss.omp_set_num_threads(1);nb.set_num_threads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    corpus,norm,store,model,w,protocol,ref=load(args)
    print('Verified',protocol['dataset'],protocol['arm'],args.selection,ref['validation']['epoch'],flush=True)
    x,enc_sec=encode_trips(model,store,device=torch.device('cpu'),batch_size=96,return_unweighted_psi=True)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite encoder output')
    t0=perf_counter();codes,centers=build_index(x,TRAIN);build_sec=perf_counter()-t0
    sha=hashlib.sha256(codes).hexdigest()
    # Save CPU features locally on the compute host for alternate quantizer fits only.
    np.save(args.out/'psi.npy',x,allow_pickle=False)
    query_ids=np.random.default_rng(2021).choice(np.arange(VAL,N),args.timed,replace=False)
    report=dict(protocol=protocol,selection=args.selection,epoch=ref['validation']['epoch'],
                kind=ref['validation']['kind'],budgets=BUDGETS,test_ids=[VAL,N],timed_ids=query_ids.tolist(),
                cpu_batch1_threads=1,encode_cpu_s=enc_sec,build_s=build_sec,code_sha256=sha,
                faiss=faiss.__version__,torch=str(torch.__version__),metrics={},
                accuracy='Coverage of GT top 10, distance/ID ties, 1000 candidates once, 0 denotes scan top 10.',
                timing='Independent in-memory raw requests. Rerank FP64. Cached targets for evaluation only.',
                weights={m:z.tolist() for m,z in w.items()})
    val_all=[];test_all=[];arrays={};truths={}
    for m in METRIC_NAMES:
        gt=load_gt_distance_matrix(protocol['dataset'],m,Path('data'))
        valtruth=true_neighbors(gt,TRAIN,VAL);truths[m]=true_neighbors(gt,VAL,N);del gt
        w2=w[m][None,:,None,:]**2
        val,_=counts_at_prefix(x,codes,centers,w2,valtruth,TRAIN,VAL)
        test,ranks=counts_at_prefix(x,codes,centers,w2,truths[m],VAL,N)
        arrays[m]=test;arrays[m+'_ranks']=ranks;arrays[m+'_val']=val
        val_all.append(val);test_all.append(test)
        row=summarise(val,test)
        row['archived_test_pq16']=ref['by_metric'][m]['pq16'];row['archived_refined']=ref['by_metric'][m]['refined']
        report['metrics'][m]=row
        print('Coverage',m,row['test'],flush=True)
    report['macro']=summarise(np.mean(val_all,axis=0),np.mean(test_all,axis=0))
    np.savez_compressed(args.out/'coverage.npz',**arrays)
    write_once(args.out/'coverage.json',report)
    print('COVERAGE COMPLETE',report['macro'],flush=True)
    if args.timed:
        xy,offsets=corpus.slice_xy_packed()
        for m in METRIC_NAMES:
            result=live(model,corpus,norm,m,codes,centers,w[m][None,:,None,:]**2,query_ids,truths[m],xy,offsets,2021)
            write_once(args.out/('timing_'+m+'.json'),result)
    print('CURVE COMPLETE',args.out,flush=True)

if __name__=='__main__':
    with torch.no_grad(): main()
