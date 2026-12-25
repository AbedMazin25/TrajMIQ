"""Paired scan control. Called by compare_requests.py --matched-scan
--paired-replay results/trajmiq_r9/labels.json --out results/trajmiq_r10/paired.json.

Keep the frozen database, scoring policies and network weights. Randomize complete
requests within each query; use one 9+7 layout, sampled cutoff, and selector.
Primary comparison: 50K vs the 8-pivot code, RAM at 500, both screened. Also
measure both unscreened, 250 screened, and the additional 200K student. Direct
reads at 500 for the 200K student and landmarks across all 1000 trips.
Use cached full queries only for separately labelled offline quality comparisons.
"""
import json, mmap, random, hashlib
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import perf_counter_ns as clock
from pathlib import Path
import numpy as np
import numba as nb
import faiss
from trajmiq.experiments.paired_replay import digest, ids, save, METRICS as M
from trajmiq.experiments.nvme_batch import base, concurrent, WORKERS, PAGE, POINT
from trajmiq.experiments.e2e import exact_distances
from trajmiq.experiments.equal_budget import lookup_select
from trajmiq.experiments.teacher_vectors import fit_pq16


@nb.njit(inline='always',fastmath=False)
def prefix(c, lut, i):
    return (lut[0,c[i,0]] + lut[1,c[i,1]] + lut[2,c[i,2]] + lut[3,c[i,3]] +
            lut[4,c[i,4]] + lut[5,c[i,5]] + lut[6,c[i,6]] + lut[7,c[i,7]] + lut[8,c[i,8]])


@nb.njit(inline='always',fastmath=False)
def residual(first, rest, i, sc, tables):
    lut,pa,pb,active,pairs,dot=tables
    s=sc
    for j in range(len(active)):
        r=active[j]; s+=lut[9+r,rest[i,r]]
    for j in range(len(pairs)):
        p=pairs[j]; a=pa[p]; b=pb[p]
        ca=first[i,a] if a<9 else rest[i,a-9]
        cb=first[i,b] if b<9 else rest[i,b-9]
        s+=dot[p,ca,cb]
    return np.float64(s)


@nb.njit(inline='always',fastmath=False)
def landmark(first,rest,i,sc,tables):
    dl,de,dx,w,mid=tables
    mx=0.; ms=0.; value=0.
    for j in range(8):
        a=float(dl[j,first[i,j]])
        mx=max(mx,a);ms+=a*a
    if mid:
        x=np.sqrt(de[0,rest[i,0]]+de[1,rest[i,1]])
        y=np.sqrt(de[2,rest[i,2]]+de[3,rest[i,3]])
        ep=max(x,y);mx=max(mx,ep)
        value+=w[4]*(ep*ep if mid==2 else .25*(x+y)*(x+y))
    value+=w[0]*(mx*mx)+w[1]*(ms*.125)
    if w[5]>0:value+=w[5]*dx[0,first[i,8]]
    if w[6]>0:value+=w[6]*(dx[1,rest[i,4]]+dx[2,rest[i,5]])
    if w[7]>0:value+=w[7]*dx[3,rest[i,6]]
    return value


@nb.njit(fastmath=False)
def common_scan(first,rest,lut,finish,tables,q,c,screened,requires_prefix):
    # Identical traversal, coarse arithmetic, selection, and ties. Only finish()
    # differs. A full landmark scan can omit the unused coarse score entirely.
    cut=np.float32(np.inf)
    if screened:
        sample=np.empty(4096,np.float32)
        for j in range(4096):sample[j]=prefix(first,lut,j*244)
        k=24 if c==250 else 40
        cut=np.partition(sample,k)[k]
    scores=np.full(c,np.inf,np.float64); best=np.full(c,-1,np.int64)
    count=0
    for i in range(len(first)):
        sc=prefix(first,lut,i) if screened or requires_prefix else np.float32(0.)
        if sc>cut or i==q:continue
        count+=1
        s=finish(first,rest,i,sc,tables)
        # Ascending IDs: a tie never displaces the current last ID.
        if s<scores[c-1]:
            pos=c-1
            while pos>0 and s<scores[pos-1]:
                best[pos]=best[pos-1];scores[pos]=scores[pos-1];pos-=1
            best[pos]=i;scores[pos]=s
    return best,count


def run(args,corpus,norm,xy,off,psi,gates,opq,enc_q,enc_l,w50,w200,lut_q,coarse,rest,pa,pb,ac,ar,ap,cross,land,piv,ep,ext,weights,frozen):
    labels=json.loads(args.paired_replay.read_text());qids=labels['qids'];gap=tuple(norm.erp_gap)
    assert qids==ids().tolist() and min(qids)>=300000 and max(qids)<980000
    assert digest(xy)==labels['xy'] and digest(off)==labels['offsets'] and labels['gap']==list(gap)
    assert frozen['manifest']==hashlib.sha256(args.paired_replay.read_bytes()).hexdigest()
    assert frozen['hashes']==[digest(a) for a in (coarse,rest,land)] and len(qids)==1000
    assert coarse.shape==(1000000,9) and rest.shape==(1000000,7) and land.shape==(1000000,16)
    assert all(weights[m][2]==weights[m][3]==0 for m in M)  # validated unclamped scores
    prev={(x[0],x[1],x[2],x[3]):x[10:] for x in frozen['rows'] if not x[4]}
    names={'50K':'trajmiq_aqd50k','200K':'trajmiq_aqd200k','LM':'mvvo16'}
    first_l=np.ascontiguousarray(land[:,[0,1,2,3,4,5,6,7,12]])
    rest_l=np.ascontiguousarray(land[:,[8,9,10,11,13,14,15]])
    assert first_l.nbytes+rest_l.nbytes==coarse.nbytes+rest.nbytes==16000000
    assert all(np.array_equal(ac[m],np.flatnonzero([np.any(gates[m][8*b:8*b+8]) for b in (0,1,6,7,8,9,12,14,15)])) for m in M)
    out=dict(manifest=frozen['manifest'],hashes=frozen['hashes'],weights=frozen['weights'],seed=20271224,
             columns='qid,j,method,C,screen,direct,hits,encode_ns,scan_ns,refine_ns,survivors,aligned_bytes,top10,cand_hash,dist_hash',rows=[])
    def scan(z,m,j,q,c,screen,is_l):
        if is_l:
            v,u=z; w=weights[m]
            dl=np.abs(piv-v[:8,None]).astype(np.float32)
            de=(ep-v[8:12,None].astype(np.float64))**2
            dx=np.stack([(b-float(u[r]))**2 for b,r in zip(ext,(0,2,3,4))])
            # Screen by a mean squared pivot discrepancy plus the weighted
            # mass term. Endpoints, max and other moments enter the final score.
            lut=np.empty((9,256),np.float32)
            if screen:
                lut[:8]=dl**2*((w[0]+w[1])/8);lut[8]=w[5]*dx[0]
            return common_scan(first_l,rest_l,lut,landmark,(dl,de,dx,w,j),q,c,screen,False)
        lut=lut_q(z,m)
        return common_scan(coarse,rest,lut,residual,(lut,pa,pb,ar[m],ap[m],cross[m]),q,c,screen,True)
    order=random.Random(out['seed'])
    with ExitStack() as stack:
        fd,cuts,_,_,storage=base.prepare(Path('results/trajmiq_ssd/porto.xy64'),False,stack,
            dict(preproc_hash=norm.preproc_hash,erp_gap=list(gap)),set(),[])
        assert np.array_equal(off,cuts) and storage['page_bytes']==PAGE==4096
        bufsize=base.round_up(PAGE-1+int(np.diff(off).max())*POINT)
        readers=[]
        for _ in range(WORKERS):
            buf=stack.enter_context(memoryview(stack.enter_context(mmap.mmap(-1,bufsize))))
            buf[:]=bytes(bufsize);readers.append(base.Direct(fd,buf))
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS));bar=Barrier(WORKERS,timeout=30)
        for f in [pool.submit(bar.wait) for r in readers]:f.result()
        def req(q,j,a,c,s,direct):
            m=M[j];before=sum(r.nbytes for r in readers)
            start=clock();trip=corpus.get_traj(q);raw=np.ascontiguousarray(trip[:,:2],np.float64)
            z=enc_l(trip,raw) if a=='LM' else enc_q(raw,w50 if a=='50K' else w200)
            enc=clock();cand,n=scan(z,m,j,q,c,s,a=='LM');searched=clock()
            if cand[-1]<0:raise RuntimeError('Underfilled screen')
            if direct:
                _,_,dist,top=concurrent(pool,readers,raw,cand,off,(j,*gap))
            else:
                dist=exact_distances(raw,cand,q,j,*gap,xy,off)
                top=cand[np.lexsort((cand,dist))[:10]].tolist()
            done=clock();traffic=sum(r.nbytes for r in readers)
            if traffic>21*(1<<30):raise RuntimeError('Direct read cap')
            if q<300000:return
            assert q not in cand and len(set(cand))==c and np.isfinite(dist).all() and n>=c
            gt=set(labels['truth'][m][iq]);h=len(gt.intersection(top))
            if h!=len(gt.intersection(cand)):raise ValueError('Coverage mismatch')
            sig=[top,digest(cand),digest(dist)]
            if (a=='LM' and not s) or (a!='LM' and s):
                if sig!=prev[q,j,names[a],c]: raise ValueError(('prior ordering or distance mismatch',q,j,a,c))
            return [q,j,a,c,s,direct,h,enc-start,searched-enc,done-searched,n,traffic-before,*sig]
        cases=[(j,a,c,True,False) for j in range(4) for a in names for c in (250,500)]
        cases+=[(j,a,500,False,False) for j in range(4) for a in names]
        cases+=[(j,a,500,True,True) for j in range(4) for a in ('200K','LM')]
        for case in cases:req(1,*case)
        print('Matched warmup completed',flush=True)
        for iq,q in enumerate(qids):
            order.shuffle(cases);seen={}
            for case in cases:
                r=req(q,*case);k=case[:4]
                if seen.setdefault(k,r[12:])!=r[12:]:raise ValueError('RAM/direct discrepancy')
                out['rows'].append(r)
            if (iq+1)%200==0:print(iq+1,'complete',flush=True)
        assert sum(r.calls for r in readers)==1001*8*500
    for key in sorted(set(tuple(r[2:6]) for r in out['rows'])):
        rows=np.asarray([r[6:12] for r in out['rows'] if tuple(r[2:6])==key],np.float64)
        print(key,len(rows),np.round([10*rows[:,0].mean(),*rows[:,1:4].mean(0)/1e6,rows[:,1:4].sum(1).mean()/1e6,rows[:,4].mean()],4),flush=True)
    save(args.out,out)
    gallery(Path(str(args.out)+'.gallery.json'), labels, out, psi, gates, opq, scan)


def gallery(saved,labels,out,psi,gates,opq,scan):
    # Offline controlled comparison on the identical ID list. No encoder timing.
    qids=labels['qids']
    report=dict(manifest=out['manifest'],hashes=out['hashes'][:2],hits={})
    qi=np.asarray(qids,dtype=np.int64)
    def hits(m,top):
        counts=[]
        for q,gt,row in zip(qids,labels['truth'][m],top):
            assert q not in row and len(set(row))==len(row) and len(row)>=500
            counts.append([len(set(gt).intersection(row[:k])) for k in (10,250,500)])
        return counts
    for j,m in enumerate(M):
        h=report['hits'][m]={};wp=np.ascontiguousarray(psi*gates[m]);index=faiss.IndexFlatL2(128);index.add(wp)
        fp=[]
        for lo in range(0,len(qi),10):
            for q,v in zip(qi[lo:lo+10],index.search(wp[qi[lo:lo+10]],501)[1]):fp.append(v[v!=q][:500])
        h['original']=hits(m,fp);del index,wp
        h['opq4']=hits(m,[lookup_select(opq[m].codes,opq[m].lookup(psi[q]*gates[m]),q,500)[0] for q in qids])
        h['residual']=hits(m,[scan(psi[q],m,j,q,500,False,False)[0] for q in qids])
    scales=[]
    for m in M:
        w=gates[m].astype(np.float32);scales.append(w/(float(np.sqrt(np.mean((psi[:50000]*w)**2)))+1e-6))
    rms=np.maximum(np.sqrt(np.mean(np.square(np.stack(scales)),axis=0)),1e-4).astype(np.float32)
    for name,scale in [('plain',np.ones(128,np.float32)),('scaled',rms)]:
        x=psi*scale;codes,books=fit_pq16(x[:50000],x,2021);assert codes.shape==(1000000,16)
        for m in M:
            w=(gates[m]/scale).reshape(16,1,8)
            def rank(q):
                lut=np.sum((w*(x[q].reshape(16,1,8)-books))**2,axis=-1,dtype=np.float32)
                return lookup_select(codes,lut[None],q,500)[0]
            report['hits'][m][name]=hits(m,[rank(q) for q in qids])
    save(saved,report)
    for arm in report['hits'][M[0]]:
        scores=np.array([report['hits'][m][arm] for m in M])*10
        print(arm,'means',scores.mean((0,1)),'C250 by measure',scores[:,:,1].mean(1),flush=True)
