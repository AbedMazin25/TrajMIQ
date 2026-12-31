"""Frozen Porto-1M ERP replay. One CPU thread; all recorded requests include encoding and reranking.
Called by the matched replay driver via --erp-budget. Give the landmark comparator
14 extra scalar residual bytes and a packed seven-bit refinement under the same payload ceiling.
"""
import json,hashlib,random
from time import perf_counter_ns as clock
import numpy as np
import numba as nb
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments.matched_scan import common_scan,landmark,residual
from trajmiq.experiments.paired_replay import ids,digest,save
from trajmiq.experiments.e2e import exact_distances


def fit_extra(x,levels):
    t=x[:50000].astype('d')
    c=np.quantile(t,np.linspace(0,1,levels+2)[1:-1])
    for _ in range(25):
        a=np.searchsorted((c[1:]+c[:-1])/2,t)
        n=np.bincount(a,minlength=levels)
        c=np.divide(np.bincount(a,weights=t,minlength=levels),n,out=c.copy(),where=n>0)
    book=np.sort(c).astype('f')
    return book,np.searchsorted((book[:-1]+book[1:])/2,x).astype('uint8')


def extended(xy,off,piv,moments,base,books):
    # Column order for the split scan: pivots, gap mass, endpoints, Vx, Vy, O.
    raw=lm.raw_features(np.ascontiguousarray(xy,dtype='f'),off,piv)
    x=np.column_stack([raw[:,:8],moments[:,0],raw[:,8:],moments[:,[2,3,4]]]).astype('f')
    assert x.shape==base.shape==(1000000,16)
    r=x-books[np.arange(16)[None,:],base]
    var=x[:50000].astype('d').var(0)
    order=np.argsort(-np.mean(r[:50000].astype('d')**2,axis=0)/np.maximum(var,1e-20),kind='stable')
    slot=np.full(16,-1,np.int32); extra=np.empty((15,256),np.float32);extra.fill(0)
    cols=[];before=float(np.sum(r[:50000].astype('d')**2))
    for k,j in enumerate(order[:15]):
        slot[j]=k;levels=256 if k<14 else 128
        book,code=fit_extra(r[:,j],levels);extra[k,:levels]=book
        cols.append(code);r[:,j]-=book[code]
    after=float(np.sum(r[:50000].astype('d')**2));assert after<before
    keys=cols[-1];bits=np.unpackbits(keys[:,None],axis=1,bitorder='little')[:,:7]
    packed=np.packbits(bits.ravel(),bitorder='little');assert packed.nbytes==875000
    pos=np.arange(len(keys))*7;pad=np.r_[packed,np.uint8(0)].astype('uint16')
    assert np.array_equal(keys,((pad[pos//8]+256*pad[pos//8+1])>>(pos%8))&127)
    rows=np.ascontiguousarray(np.column_stack([base[:,9:],*cols[:14]]))
    size=9000000+rows.nbytes+packed.nbytes+books.nbytes+extra.nbytes+slot.nbytes+piv.nbytes+4*8*8
    assert size<30954912 and size>30900000
    return rows,packed,extra,slot,dict(payload=size,order=order.tolist(),train_sse=[before,after])


@nb.njit(inline='always',fastmath=False)
def wide_score(first,rest,i,coarse,tables):
    q,w,books,extra,slot,packed=tables
    sq=0.;mx=0.;start=0.;end=0.;mass=0.;vec=0.;orient=0.
    for j in range(16):
        c=first[i,j] if j<9 else rest[i,j-9]
        z=np.float64(books[j,c]);k=slot[j]
        if k==14:
            pos=7*i;byte=pos//8;offset=pos%8
            bits=np.int64(packed[byte])
            if offset>1:bits+=256*np.int64(packed[byte+1])
            z+=extra[k,(bits>>offset)&127]
        elif k>=0:z+=extra[k,rest[i,k+7]]
        v=(q[j]-z)**2
        if j<8:
            mx=max(mx,v);sq+=v
        elif j==8:mass=v
        elif j<11:start+=v
        elif j<13:end+=v
        elif j<15:vec+=v
        else:orient=v
    return w[0]*max(mx,start,end)+w[1]*sq*.125+w[4]*(np.sqrt(start)+np.sqrt(end))**2*.25+w[5]*mass+w[6]*vec+w[7]*orient


def run_budget(args,corpus,norm,xy,off,enc_q,enc_l,w50,w200,lut_q,coarse,rest,pa,pb,ar,ap,cross,land,piv8,piv,ep,ext,weights,frozen,moments):
    raw=args.paired_replay.read_bytes(); labels=json.loads(raw); Q=labels['qids']; gap=tuple(norm.erp_gap)
    assert ids().tolist()==Q and len(Q)==1000 and hashlib.sha256(raw).hexdigest()==frozen['manifest']
    assert labels['xy']==digest(xy) and labels['offsets']==digest(off) and labels['gap']==list(gap)
    assert frozen['hashes']==[digest(z) for z in (coarse,rest,land)]
    m='erp';w=weights[m];assert w[2]==w[3]==0
    reorder=[*range(8),12,8,9,10,11,13,14,15]
    base=np.ascontiguousarray(land[:,reorder]);first=np.ascontiguousarray(base[:,:9]);tail=np.ascontiguousarray(base[:,9:]);books=np.vstack([piv,ext[0],ep,*ext[1:]]).astype('f')
    wide,packed,extra,slot,meta=extended(xy,off,piv8,moments,base,books)
    print('Extended landmark fit',meta,flush=True)
    old={(r[0],r[2],r[3]):r[10:] for r in frozen['rows'] if r[1]==3 and not r[4]}
    def ask(q,a,c,gt,validate=False):
        t0=clock();trip=corpus.get_traj(q);pts=np.ascontiguousarray(trip[:,:2],dtype='d')
        if a in ('50K','200K'):
            z=enc_q(pts,w50 if a=='50K' else w200);t1=clock()
            lut=lut_q(z,m);tables=(lut,pa,pb,ar[m],ap[m],cross[m]);cand,n=common_scan(coarse,rest,lut,residual,tables,q,c,True,True)
        else:
            v,u=enc_l(trip,pts);t1=clock()
            dl=np.abs(piv-v[:8,None]).astype('f');dm=(ext[0]-float(u[0]))**2
            lut=np.empty((9,256),np.float32);lut[:8]=dl**2*((w[0]+w[1])/8);lut[8]=w[5]*dm
            if a=='LM':
                de=(ep-v[8:12,None].astype('d'))**2;dx=np.stack([dm,*[(ext[j]-float(u[k]))**2 for j,k in ((1,2),(2,3),(3,4))]])
                cand,n=common_scan(first,tail,lut,landmark,(dl,de,dx,w,3),q,c,True,False)
            else:
                vec=np.asarray([*v[:8],u[0],*v[8:12],u[2],u[3],u[4]],np.float64)
                tables=(vec,w,books,extra,slot,packed);cand,n=common_scan(first,wide,lut,wide_score,tables,q,c,True,False)
        t2=clock();ds=exact_distances(pts,cand,q,3,*gap,xy,off);top=cand[np.lexsort((cand,ds))[:10]].tolist();t3=clock()
        assert n>=c and len(set(cand))==c and cand[-1]>=0 and q not in cand and np.isfinite(ds).all()
        assert len(gt.intersection(top))==len(gt.intersection(cand))
        if gt and a in ('50K','200K'):assert [top,digest(cand),digest(ds)]==old[q,'trajmiq_aqd'+a.lower(),c]
        if validate and a=='wide':
            # Independent reconstruction, bit unpacking and exhaustive check of the survivor list.
            scores=lut[np.arange(9)[None,:],first];sc=np.add.accumulate(scores,axis=1,dtype=np.float32)[:,-1]
            sample=sc[np.arange(4096)*244];cut=np.sort(sample)[24 if c==250 else 40]
            ok=np.flatnonzero((sc<=cut)&(np.arange(len(sc))!=q));assert n==len(ok)
            vals=books[np.arange(16)[None,:],base[ok]].astype('d')
            key=np.unpackbits(packed,bitorder='little').reshape(-1,7)[ok]@(1<<np.arange(7))
            for j,k in enumerate(slot):
                if k>=0:vals[:,j]+=extra[k,key if k==14 else wide[ok,7+k]]
            d2=(vals-vec)**2;st=d2[:,9:11].sum(1);en=d2[:,11:13].sum(1)
            s=w[0]*np.maximum(np.maximum(st,en),d2[:,:8].max(1))+w[1]*d2[:,:8].mean(1)+w[4]*.25*(np.sqrt(st)+np.sqrt(en))**2+w[5]*d2[:,8]+w[6]*d2[:,13:15].sum(1)+w[7]*d2[:,15]
            assert np.array_equal(ok[np.lexsort((ok,s))[:c]],cand)
        return [q,a,c,len(gt.intersection(top)),t1-t0,t2-t1,t3-t2,n,digest(cand),digest(ds),top]
    cases=[(a,c) for a in ('50K','200K') for c in (250,500)]+[(a,c) for a in ('LM','wide') for c in (250,375,500,625,750,1000)]
    for a,c in cases:ask(1,a,c,set(),True)
    print('Warm-up and independent decoding checks passed',flush=True)
    rows=[];rng=random.Random(20271231)
    for i,q in enumerate(Q):
        rng.shuffle(cases);gt=set(labels['truth'][m][i]);rows.extend(ask(q,a,c,gt,i==0) for a,c in cases)
        if (i+1)%100==0:print('Complete:',i+1,flush=True)
    assert len(rows)==16000
    save(args.out,dict(extended=meta,hashes=frozen['hashes'],manifest=frozen['manifest'],seed=20271231,rows=rows))
    for a,c in sorted(cases):
        data=[r for r in rows if r[1:3]==[a,c]]
        print(a,c,sum(r[3] for r in data)/100,sum(sum(r[4:7]) for r in data)/1e9,flush=True)
