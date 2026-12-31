#!/usr/bin/env python3
"""Single-query RAM replication of frozen Porto-1M pilot choices. No tuning."""
from pathlib import Path
from time import perf_counter_ns
import argparse
import random
import os
import sys
from trajmiq.experiments.landmark_fusion import (arrays, read, write, check, get_truth, METRICS,
                                                SUBSETS, fused, req, eq, np, lm, torch)


def run(out):
    threads=req.single_thread_cpu()
    source=Path('results/trajmiq_r6/equal_porto_1m')
    spec=read(source/'frozen.json');pilot=read(source/'pilot.json')
    check(spec['same_spatial_score'] and spec['dataset']=='porto_1m','Not the common-score trial')
    corpus,model,psi,gates,books,codes,piv,lb,norm,val,test,vn=arrays('porto_1m')
    del psi
    check(all(eq.digest(c)==spec['code_sha'][str(b)] for b,c in codes.items()),'Changed layout')
    xy,off=corpus.slice_xy_packed();truth=get_truth('porto_1m',False,test,len(corpus))
    settings=pilot['methods']; splits={b:np.ascontiguousarray(np.r_[lb[:12-b],lb[12:]]) for b in (0,4,8)}
    # All policies are frozen; the deeper pure landmark controls change only C.
    cases=[('Q16',250),('L16',250),('hybrid_shortlist',250),('analytical_shortlist',250),
           ('analytical_shortlist',500),('analytical_shortlist',1000)]
    def request(q,j,k,c):
        m=METRICS[j];b,t,beta,w=settings[k][m];db=codes[b]
        t0=perf_counter_ns();trip=corpus.get_traj(q)
        if w:z=req.encode(model,req.e2e.preprocess(trip,norm,model),None)
        if b<16 and t>=0:x=lm.encode_query(trip,piv[:12-b])
        t1=perf_counter_ns()
        if b==16:
            lut=np.sum(gates[m].reshape(16,1,8)**2*(z.reshape(16,1,8)-books)**2,axis=-1)
            ids=eq.lookup_select(db,lut[None],q,c)[0]
        else:
            l=12-b;book=splits[b]
            if t>=0:
                dl=np.abs(book[:l]-x[:l,None]);de=(book[l:].astype(np.float64)-x[l:,None].astype(np.float64))**2
            else:dl=np.empty((l,256),np.float32);de=np.empty((4,256),np.float64)
            if w:
                selected=list(SUBSETS[b]);g=gates[m].reshape(16,1,8)[selected]
                dq=np.sum(g**2*(z.reshape(16,1,8)[selected]-books[selected])**2,axis=-1)
            else:dq=np.empty((0,256),np.float32)
            ids=fused(db,dl,de,dq,(j,q),float(w),float(t),float(beta),c)
        t2=perf_counter_ns();query=np.ascontiguousarray(trip[:,:2],dtype=np.float64)
        d=req.e2e.exact_distances(query,ids,q,j,*norm.erp_gap,xy,off);ans=ids[np.lexsort((ids,d))[:10]].tolist()
        t3=perf_counter_ns()
        check(len(ids)==len(set(ids))==c and q not in ids,'Invalid shortlist')
        if q not in truth[m]:return None
        target=set(truth[m][q]);prefix=[len(set(ids[:i])&target) for i in (10,50,250)]
        check(prefix==pilot['records'][k][m][q-test[0]]['counts'],'Archived prefix mismatch')
        return ids,dict(qid=q,metric=m,method=k,depth=c,answers=ans,hits=len(target&set(ans)),
                        digest=eq.digest(ids),encode_ms=(t1-t0)/1e6,search_ms=(t2-t1)/1e6,
                        refine_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6)
    jobs=[(j,k,c) for j in range(3) for k,c in cases]
    for q in (0,1):
        for j,k,c in jobs:request(q,j,k,c)
    rng=random.Random(2021);rows=[];seen={}
    for repeat in (1,2):
        order=test.copy();rng.shuffle(order)
        for q in order:
            rng.shuffle(jobs);prefixes={}
            for j,k,c in jobs:
                ids,v=request(q,j,k,c)
                sig=(v['digest'],v['answers']);check(seen.setdefault((q,j,k,c),sig)==sig,'Pass mismatch')
                if k=='analytical_shortlist':prefixes[j,c]=ids
                rows.append(dict(repeat=repeat,**v))
            for j in range(3):
                for n in (250,500):check(np.array_equal(prefixes[j,n],prefixes[j,1000][:n]),'Not same prefix')
        print('REPLAY PASS COMPLETE',repeat,flush=True)
    summary={}
    for method,c in cases:
        x=[r for r in rows if r['method']==method and r['depth']==c]
        check(len(x)==1200,'Incomplete records')
        ts=[v['total_ms'] for v in x];summary[method+'_'+str(c)]=dict(recall=float(np.mean([v['hits'] for v in x]))/10,
            ms=float(np.mean(ts)),p95=float(np.percentile(ts,95)),encode=float(np.mean([v['encode_ms'] for v in x])))
    write(out,dict(threads=threads,summary=summary,frozen_sha=pilot['frozen_sha'],rows=rows,
                   protocol='Warm one thread, two randomized passes, 200 distinct benchmark IDs x 3 measures. Timed from raw trip through top ten. No test optimization. Fixed 16B gallery record, C=250 primary, plus analytical 500 and 1000 at unchanged scores.'))
    print('COST COMPLETE',summary,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if os.path.lexists(a.out):ap.error('Require new output file')
    with torch.no_grad():run(a.out)
