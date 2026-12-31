#!/usr/bin/env python3
"""Exploratory three-measure landmark + TrajMIQ side study, never edits the paper.

From the repository root: python3 -m trajmiq.experiments.landmark_fusion --dataset porto --out results/trajmiq_r6/porto
Datasets porto, tdrive, geolife, porto_1m. Reuse fitted records exactly. Select
one physical 16B layout, with per-measure scoring, on validation only. The tail
queries are an existing benchmark, not an untouched prospective study.
"""
from pathlib import Path
import argparse
import hashlib
import heapq
import json
import os
import random
import sys
from time import perf_counter_ns

os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numba as nb
import numpy as np
import torch
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments import landmark_budget as scalar
from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import matched_requests as req
from trajmiq.experiments.refine_1m import SharedScan,load_gt
from trajmiq.experiments.landmark_labels import ids as split_ids

R=Path('results'); METRICS=('hausdorff','dtw','frechet'); DEPTHS=(10,50,250)
# Fixed inventories: set, half-sum, half-difference, mass, then extra set,
# sequence, path and directional context. The same bytes serve every measure.
SUBSETS={4:(2,8,9,14),8:(2,8,9,14,4,6,11,15)}
# Absolute scales come from validation-gallery 250th distances before fitting.
MIX=(0.,.001,.01,.1,1.,10.,100.,1000.)
# 0: original landmark score. Others blend that score with mean squared pivot
# error plus an endpoint discrepancy. The latter may be disabled entirely.
ANALYTIC=((0.,0.),(.5,0.),(1.,0.),(.5,.25),(1.,.25),(.5,1.),(1.,1.),(.5,4.),(1.,4.))


def check(ok,msg):
    if not ok:raise ValueError(msg)


def read(f):return json.loads(f.read_text())


def write(f,d):
    payload=json.dumps(d,allow_nan=False)
    with f.open('x') as h:h.write(payload+'\n')
    return hashlib.sha256(f.read_bytes()).hexdigest()


@nb.njit(fastmath=False)
def parts(codes,dl,de,dq,m):
    # Return transient score components for validation-grid evaluation only.
    n=len(codes);l=dl.shape[0];b=dq.shape[0]
    v=np.empty((4,n),np.float64)
    for i in range(n):
        worst=np.float32(0);mean=0.
        for j in range(l):
            a=dl[j,codes[i,j]];worst=max(worst,a);mean+=np.float64(a)**2
        side=0.
        if m:
            start=np.sqrt(de[0,codes[i,l]]+de[1,codes[i,l+1]])
            end=np.sqrt(de[2,codes[i,l+2]]+de[3,codes[i,l+3]])
            worst=max(worst,np.float32(max(start,end)))
            side=((start+end)*.5)**2 if m==1 else max(start,end)**2
        learned=np.float32(0)
        for j in range(b):learned+=dq[j,codes[i,l+4+j]]
        v[0,i]=np.float64(worst)**2;v[1,i]=mean/l;v[2,i]=side;v[3,i]=learned
    return v


@nb.njit(fastmath=False)
def best(v,q,a,t,b,w):
    h=[(-np.inf,np.int64(-1)) for _ in range(250)]
    for i in range(v.shape[1]):
        if i==q:continue
        d=a*v[0,i]+t*v[1,i]+b*v[2,i]+w*v[3,i]
        if d < -h[0][0]:heapq.heapreplace(h,(-d,-i))
    return -h[0][0],unpack(h)


@nb.njit(fastmath=False)
def unpack(h):
    z=np.empty(250,np.int64)
    for j in range(249,-1,-1):z[j]=-heapq.heappop(h)[1]
    return z


@nb.njit(fastmath=False)
def fused(codes,dl,de,dq,m,weight,theta,beta,depth=250):
    # One physical pass over each row, including when a view is ablated.
    l=dl.shape[0];b=dq.shape[0]
    h=[(-np.inf,np.int64(-1)) for _ in range(depth)]
    for i in range(len(codes)):
        if i==m[1]:continue
        worst=np.float32(0);mean=0.;side=0.
        if theta>=0:
            for j in range(l):
                a=dl[j,codes[i,j]];worst=max(worst,a)
                if theta>0:mean+=np.float64(a)**2
            if m[0]:
                start=np.sqrt(de[0,codes[i,l]]+de[1,codes[i,l+1]])
                end=np.sqrt(de[2,codes[i,l+2]]+de[3,codes[i,l+3]])
                worst=max(worst,np.float32(max(start,end)))
                if theta>0:side=((start+end)*.5)**2 if m[0]==1 else max(start,end)**2
        learned=np.float32(0)
        if weight>0:
            for j in range(b):learned+=dq[j,codes[i,l+4+j]]
        score=weight*learned
        if theta>=0:score+=(1.-theta)*(np.float64(worst)**2)+theta*(mean/l+beta*side)
        if score < -h[0][0]:heapq.heapreplace(h,(-score,-i))
    result=np.empty(depth,np.int64)
    for j in range(depth-1,-1,-1):result[j]=-heapq.heappop(h)[1]
    return result


def arrays(ds):
    big=ds=='porto_1m';datadir=Path('data')
    if big:
        corpus=lm.load_raw_dataset(datadir/ds);norm=lm.IsotropicNormalizer.fit_on_train(corpus,(0,50000))
        model,psi,meta=req.load_model('shared',norm)
        gates={m:model.gates.get_effective_channel_weights(m).numpy().ravel() for m in METRICS}
        shared=SharedScan(gates['dtw'],psi,np.ones(128,np.float32))
        qc,books=shared.codes,shared.centers
        fit=read(R/'trajmiq_r5/landmark_fit/fit.json');ref=read(R/'trajmiq_r5/ram/validation.json')
        check(eq.digest(qc)==ref['metadata']['code_sha']['shared'] and norm.preproc_hash==fit['preproc_hash'],'Changed shared codes')
        lmrec=np.load(R/'trajmiq_r5/landmark_fit/codes.npy',allow_pickle=False)
        piv=np.asarray(fit['candidates'][fit['source']]['pivots'],np.float32);lb=np.asarray(fit['books'],np.float32)
        check(eq.digest(lmrec)==fit['code_sha'] and eq.digest(lb)==fit['candidates'][fit['source']]['books_sha'],'Changed landmark codes')
        val=split_ids()[1].tolist();test=list(range(999800,1000000));vn=999800
    else:
        model=None;corpus=lm.load_raw_dataset(datadir,ds);norm=lm.IsotropicNormalizer.fit_on_train(corpus,(0,6000))
        psi,gates,info=eq.load_joint(ds,2021);qc,books=eq.fit_pq(psi,16,2021)
        ref=read(R/f'trajmiq_r3/active_{ds}.json')
        check(ref['source']['psi_sha256']==info['psi_sha256'] and norm.preproc_hash==info['preproc_hash'],'Wrong feature order')
        idx=read(R/f'trajmiq_r4/landmarks_{ds}.json')['runs']['ours_shared_16']['indexes']['shared']
        piv=np.asarray(idx['pivots'],np.float32);lb=np.asarray(idx['books'],np.float32)
        x=lm.raw_features(np.ascontiguousarray(corpus.flat_xyt[:,:2],np.float32),corpus.offsets,piv)
        lmrec=lm.quantize(x,lb);check(eq.digest(lmrec)==idx['codes_sha256'],'Landmark refit differs')
        val=list(range(6000,7000));test=list(range(7000,10000));vn=7000
    check(qc.shape==lmrec.shape==(len(corpus),16) and books.shape==(16,256,8),'Bad storage')
    layouts={0:lmrec,16:qc}
    for b,blocks in SUBSETS.items():
        layouts[b]=np.ascontiguousarray(np.column_stack([lmrec[:,:12-b],lmrec[:,12:],qc[:,blocks]]))
    for x in layouts.values():check(x.shape==qc.shape and x.dtype==np.uint8 and x.flags.c_contiguous,'Noncontiguous code')
    return corpus,model,psi,gates,books,layouts,piv,lb,norm,val,test,vn


def get_truth(ds,validation,qids,n):
    out={}
    for m in METRICS:
        if ds=='porto_1m':
            if validation:
                lab=read(R/f'trajmiq_r5/labels/{m}.json');check(qids==lab['validation_ids'],'Wrong query IDs')
                truth=lab['val_top10']
            else:truth=load_gt(Path(f'data/porto_1m/gt_exact_q999800_Q200_N1000000_tr50000_e2175191_{m}.npy')).tolist()
        else:
            gt=eq.load_gt_distance_matrix(ds,m,Path('data'))
            check(eq.digest(gt)==read(R/f'trajmiq_r3/active_{ds}.json')['source']['gt_float32_sha256'][m],'Wrong GT')
            truth=eq.true_neighbors(gt,qids[0],n).tolist();del gt
        out[m]=dict(zip(qids,truth));check(len(out[m])==len(qids),'Incomplete truth')
    return out


def run(ds,out,same_spatial_score):
    threads=req.single_thread_cpu();big=ds=='porto_1m'
    corpus,model,psi,gates,books,codes,piv,lb,norm,val,test,vn=arrays(ds)
    xy,off=corpus.slice_xy_packed();N=len(corpus)
    blocks={0:[],16:list(range(16)),**{k:list(v) for k,v in SUBSETS.items()}}
    def vector(q):return req.encode(model,req.e2e.preprocess(corpus.get_traj(q),norm,model),None) if big else psi[q]
    def components(q,b,mu,vec,include_q=True):
        l=12-b
        if b==16:raise ValueError('Use full TrajMIQ baseline directly')
        x=lm.encode_query(corpus.get_traj(q),piv[:l]);dl=np.abs(lb[:l]-x[:l,None]);de=(lb[12:].astype(np.float64)-x[l:,None].astype(np.float64))**2
        dq=qlut(vec,mu)[blocks[b]] if b and include_q else np.empty((0,256),np.float32)
        return dl,de,dq
    def qlut(vec,mu):
        # Preserve the producer's FP32 operation order in each reference study.
        w=gates[mu].reshape(16,1,8)
        if not big:return np.sum(((vec*gates[mu]).reshape(16,1,8)-books*w)**2,axis=-1,dtype=np.float32)
        delta=vec.reshape(16,1,8)-books
        return np.sum(w**2*delta**2,axis=-1)
    def count(ids,gt):
        x=np.isin(ids,gt);return np.array([x[:d].sum() for d in DEPTHS],dtype=np.int64)
    gt=get_truth(ds,True,val,vn)
    vectors={q:vector(q) for q in val}
    # Validate separate selection objectives. No mixing of best test outcomes.
    scales={};hist={};coeffs={}
    for b in (0,4,8):
        for j,m in enumerate(METRICS):
            label=f'{b}_{m}';db=codes[b][:vn];den=[]
            if b:
                for q in val:
                    v=parts(db,*components(q,b,m,vectors[q]),j)
                    a=best(v,q,1.,0.,0.,0.)[0];h=best(v,q,0.,0.,0.,1.)[0]
                    if a>0 and h>0:den.append(a/h)
                check(len(den)>=len(val)//2,'Score calibration degenerate')
                scales[label]=float(np.median(den))
                # First member = retained landmarks only. Last = retained Q bytes only.
                weights=[(1.,0.,0.,r*scales[label]) for r in MIX]+[(0.,0.,0.,1.)]
            else:weights=[(1-t,t,t*z,0.) for t,z in ANALYTIC]
            hits=np.zeros((len(weights),3),dtype=np.int64)
            for q in val:
                v=parts(db,*components(q,b,m,vectors[q]),j)
                for ii,coef in enumerate(weights):
                    _,ids=best(v,q,*coef);hits[ii]+=count(ids,gt[m][q])
            hist[label]=hits.tolist();coeffs[label]=weights
            print('Validated',label,flush=True)
    policy={}
    for objective,col in [('scan',0),('shortlist',2)]:
        selected={};valbest={}
        for b in (0,4,8):
            v=[]
            for j,m in enumerate(METRICS):
                key=f'{b}_{m}'
                if b and same_spatial_score:
                    # Hold the spatial scoring parameters selected on L16 fixed. Only
                    # refit the existing learned coefficient grid on validation.
                    theta,beta=ANALYTIC[selected['0_'+m]]
                    if theta>0:
                        tag=key+'_'+objective
                        weights=[(1.-theta,theta,theta*beta,w*scales[key]) for w in MIX]+[(0.,0.,0.,1.)]
                        hits=np.zeros((len(weights),3),dtype=np.int64)
                        for q in val:
                            parts_q=parts(codes[b][:vn],*components(q,b,m,vectors[q]),j)
                            for ii,coef in enumerate(weights):hits[ii]+=count(best(parts_q,q,*coef)[1],gt[m][q])
                        hist[tag]=hits.tolist();coeffs[tag]=weights
                all_scores=hist.get(key+'_'+objective,hist[key]);best_i=max(range(len(all_scores)),key=lambda i:(all_scores[i][col],all_scores[i][2-col],-i))
                selected[key]=best_i;v.append(all_scores[best_i])
            valbest[b]=np.sum(v,axis=0).tolist()
        winner=max((4,8),key=lambda b:(valbest[b][col],valbest[b][2-col],-b))
        policy[objective]=dict(layout=winner,indices=selected,validation=valbest)
    out.mkdir(parents=True,exist_ok=False)
    metadata=dict(dataset=ds,validation_ids=val,validation_gallery=vn,preproc=norm.preproc_hash,layout_blocks=blocks,
                  code_sha={k:eq.digest(x) for k,x in codes.items()},threads=threads,policy=policy,coefficients=coeffs,scales=scales,
                  validation_hit_totals=hist,scope='Exploratory frozen codes, 16 bytes total, original full records for controls only. One global layout per validation objective, individual measure coefficients. Spatial score = max of pivot and applicable endpoint discrepancies. Fused = spatial squared + lambda x weighted ADC of retained TrajMIQ blocks. lambda calibrated by median ratio of 250th scores on validation. Alternative purely analytical L16 interpolates squared max with mean squared landmark discrepancy plus weighted endpoint discrepancy. No certified distance claims. 10K: precomputed neural embeddings and coverage, no timing. Porto-1M: fresh raw RAM requests at depth 250, timing includes exact reranking. Test benchmarks were used by earlier studies.')
    metadata['same_spatial_score']=same_spatial_score
    if same_spatial_score:
        metadata['scope']+=' Sensitivity study: both hybrids and landmark-only ablations inherit the analytical L16 score coefficients chosen for that measure and objective on validation. The 16B layout and blend weights still use only validation scores.'
    digest=write(out/'frozen.json',metadata);print('SELECTION FROZEN',policy,flush=True)
    gt=get_truth(ds,False,test,N)
    methods={'Q16':{},'L16':{}}
    for m in METRICS:
        methods['Q16'][m]=(16,0.,0.,1.);methods['L16'][m]=(0,0.,0.,0.)
        for obj in policy:
            p=policy[obj];b=p['layout']
            key='0_'+m;idx=p['indices'][key];t,beta=ANALYTIC[idx]
            methods.setdefault('analytical_'+obj,{})[m]=(0,t,beta,0.)
            key=f'{b}_{m}';idx=p['indices'][key];coef=coeffs.get(key+'_'+obj,coeffs[key])[idx]
            if not same_spatial_score:t,beta=0.,0.
            methods.setdefault('hybrid_'+obj,{})[m]=(b,-1. if idx==len(MIX) else t,beta,coef[3])
            methods.setdefault('landmark_only_'+obj,{})[m]=(b,t,beta,0.)
            methods.setdefault('learned_only_'+obj,{})[m]=(b,-1.,0.,1.)
    # Evaluate identical scoring rules once per trip (including tied ablation arms).
    def request(q,j,b,t,beta,w):
        m=METRICS[j];db=codes[b];begin=perf_counter_ns()
        z=vector(q) if w else None
        if b==16:
            ids=eq.lookup_select(db,qlut(z,m)[None],q,250)[0]
        else:
            if t<0:
                dl=np.empty((12-b,256),np.float32);de=np.empty((4,256),np.float64);dq=qlut(z,m)[blocks[b]]
            else:dl,de,dq=components(q,b,m,z,w>0)
            ids=fused(db,dl,de,dq,(j,q),float(w),float(t),float(beta))
        search=perf_counter_ns()
        if big:
            qxy=np.ascontiguousarray(corpus.get_traj(q)[:,:2],dtype=np.float64)
            d=req.e2e.exact_distances(qxy,ids,q,j,*norm.erp_gap,xy,off)
            ans=ids[np.lexsort((ids,d))[:10]]
        finish=perf_counter_ns()
        check(q not in ids and len(set(ids))==250 and ids.min()>=0 and ids.max()<N,'Invalid prefix')
        if q not in gt[m]:return None
        counts=count(ids,gt[m][q]).tolist()
        if big:check(len(set(ans)&set(gt[m][q]))==counts[-1],'Cached top-ten vs live ranking differs')
        if (q-test[0])<4 and b!=16:
            v=parts(db,*components(q,b,m,vector(q)),j)
            explicit=v[3]*w if t<0 else (1.-t)*v[0]+t*(v[1]+beta*v[2])+w*v[3]
            expect=lm.adapter.top(explicit,q,250)
            check(np.array_equal(ids,expect),'Fused scan differs from unfused reference')
        return dict(counts=counts,scan_ms=(search-begin)/1e6 if big else None,total_ms=(finish-begin)/1e6 if big else None)
    specs={m:list(dict.fromkeys(policy_m[m] for policy_m in methods.values())) for m in METRICS}
    for j,m in enumerate(METRICS):
        for point in specs[m]:request(0,j,*point)
    raw={};rng=random.Random(2021);order=list(test);rng.shuffle(order)
    for i,q in enumerate(order):
        todo=[(j,point) for j,m in enumerate(METRICS) for point in specs[m]];rng.shuffle(todo)
        for j,point in todo:raw[q,j,point]=request(q,j,*point)
        if i%max(1,len(test)//4)==0:print('Evaluated',i+1,'of',len(test),flush=True)
    rows={}
    for k,config in methods.items():
        rows[k]={m:[raw[q,j,config[m]] for q in test] for j,m in enumerate(METRICS)}
        a=np.array([[x['counts'] for x in rows[k][m]] for m in METRICS]);print(k,'recall',a.mean(axis=(0,1))*10,flush=True)
    # Recreate both existing controls before treating any results as usable.
    if big:
        previous=read(R/'trajmiq_r5/ram/test.json')
        for x in previous['rows']:
            if x['method'] not in ('landmarks','shared') or x['depth'] not in (0,50,250):continue
            name='L16' if x['method']=='landmarks' else 'Q16';j=(0,50,250).index(x['depth'])
            check(rows[name][x['metric']][x['qid']-test[0]]['counts'][j]==x['covered'],'Prior 1M score differs')
    else:
        l=read(R/f'trajmiq_r4/landmarks_{ds}.json')['runs']['ours_shared_16']['test']['per_query']
        with np.load(R/f'trajmiq_r3/active_{ds}.npz',allow_pickle=False) as orig:
            for m in METRICS:
                for k,y in [('Q16',orig[f'plain_16_{m}_test_vs_all']),('L16',np.asarray(l[m])[:,:3])]:
                    check(np.array_equal(np.array([x['counts'] for x in rows[k][m]]),np.rint(y*10)), 'Prior 10K score differs')
    write(out/'pilot.json',dict(dataset=ds,frozen_sha=digest,query_ids=test,methods=methods,records=rows))
    print('FUSION COMPLETE',ds,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dataset',choices=('geolife','porto','tdrive','porto_1m'),required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--same-spatial-score',action='store_true',help='Give both components the same validation-chosen spatial scoring rule as the analytical control')
    a=ap.parse_args()
    if os.path.lexists(a.out):ap.error('Require new pilot path')
    with torch.no_grad():run(a.dataset,a.out,a.same_spatial_score)
