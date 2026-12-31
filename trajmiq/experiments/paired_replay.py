#!/usr/bin/env python3
"""Porto CPU replay, with a new query sample, not a new corpus.

From the repository root run this script with --out labels.json, then run
  NUMBA_NUM_THREADS=1 python3 -m trajmiq.experiments.compare_requests --paired-replay labels.json --out replay.json
The 50k query model and eight-pivot moment code, four-measure recall@10
and mean RAM time at C=500, are primary. C=250, the 200k extension, and
8-worker direct reads for the first 64 draws at C=500 are secondary.
No policy, threshold, codebook, network or pivot selection on these IDs.
"""
from pathlib import Path
from time import perf_counter_ns as clock
import argparse, hashlib, json, os, sys

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[k] = '1'
    os.environ['NUMBA_NUM_THREADS'] = '8'
import numpy as np

SEED = 20271223
METRICS = ('hausdorff','dtw','frechet','erp')
N = 1_000_000
ARMS = ('trajmiq_aqd50k','trajmiq_aqd200k','mvvo16')


def ids():
    return np.random.default_rng(SEED).choice(680000,1000,replace=False)+300000


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def save(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(payload, f, allow_nan=False, separators=(',',':'))
        f.write('\n')


def reference(out):
    from trajmiq.core.exact_bnb import PackedSTRTreeIndex
    from trajmiq.core.preprocess import IsotropicNormalizer, load_raw_dataset
    from trajmiq.experiments.exact_cpu import _brute_force_1t_topk
    corpus = load_raw_dataset(Path('data/porto_1m'))
    xy, off = corpus.slice_xy_packed()
    norm = IsotropicNormalizer.fit_on_train(corpus,(0,50000))
    q = ids()
    assert len(corpus) == N and norm.preproc_hash == 'e2175191e91dfdf2'
    assert len(set(q)) == 1000 and q.min() >= 300000 and q.max() < 980000
    manifest = dict(qids=q.tolist(),seed=SEED,xy=digest(xy),offsets=digest(off),norm=norm.preproc_hash,
                    gap=list(norm.erp_gap),exhaustive_per_metric=8,truth={})
    for j,m in enumerate(METRICS):
        tree = PackedSTRTreeIndex(xy,off,N,m,*norm.erp_gap,train_end=50000,fanout=16)
        top,_,calls = tree.query_batch_exact(q,k_top=10,n_threads=8)
        assert top.shape==(1000,10) and top.min()>=0 and top.max()<N
        assert all(len(set(row))==10 and qi not in row for qi,row in zip(q,top))
        for qi,row in zip(q[:8],top[:8]):
            ref,_ = _brute_force_1t_topk(xy[off[qi]:off[qi+1]],qi,xy,off,N,j,*norm.erp_gap,10)
            if not np.array_equal(row,ref): raise ValueError((m,qi,row,ref))
        manifest['truth'][m] = top.tolist()
        print(m,'complete, eight ordered checks passed;',calls,'candidate calls',flush=True)
        del tree
    save(out,manifest)


def replay(args,corpus,norm,xy,off,enc_aqd,enc_mvvo,scan,w50,w200,weights,coarse,residual,land,cross):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from threading import Barrier
    import mmap, random
    from trajmiq.experiments.nvme_batch import WORKERS, PAGE, POINT, base, concurrent
    from trajmiq.experiments.e2e import exact_distances
    labels = json.loads(args.paired_replay.read_text())
    qids = labels['qids']
    assert qids == ids().tolist() and labels['xy']==digest(xy) and labels['offsets']==digest(off)
    assert labels['gap']==list(norm.erp_gap) and labels['norm']==norm.preproc_hash
    assert coarse.nbytes+residual.nbytes == land.nbytes == 16*N
    assert sum(x.nbytes for x in cross.values())==8*1024**2
    report = dict(seed=SEED,manifest=hashlib.sha256(args.paired_replay.read_bytes()).hexdigest(),
                  hashes=list(map(digest,(coarse,residual,land))),weights={m:w.tolist() for m,w in weights.items()},
                  model_bytes=[sum(a.nbytes for a in w.values()) for w in (w50,w200)],rows=[])
    rng = random.Random(SEED)
    reads = 0
    with ExitStack() as stack:
        info = dict(preproc_hash=norm.preproc_hash,erp_gap=list(norm.erp_gap))
        fd,cuts,_,_,storage=base.prepare(Path('results/trajmiq_ssd/porto.xy64'),False,stack,info,set(),[])
        if not np.array_equal(cuts,off): raise RuntimeError('Wrong pack')
        report['pack_bytes']=storage['pack_bytes']
        extent=base.round_up(PAGE-1+int(np.diff(off).max())*POINT)
        readers=[]
        for _ in range(WORKERS):
            buf=stack.enter_context(memoryview(stack.enter_context(mmap.mmap(-1,extent))))
            buf[:]=bytes(extent)
            readers.append(base.Direct(fd,buf))
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
        barrier=Barrier(WORKERS,timeout=20)
        for f in [pool.submit(barrier.wait) for _ in readers]: f.result()
        def request(q,j,arm,c,direct):
            nonlocal reads
            m=METRICS[j]
            t0=clock()
            trip=corpus.get_traj(q)
            raw=np.ascontiguousarray(trip[:,:2],dtype=np.float64)
            z,mv=(None,enc_mvvo(trip,raw)) if arm=='mvvo16' else (enc_aqd(raw,w50 if arm==ARMS[0] else w200),None)
            t1=clock()
            cand=scan(arm,m,j,q,z,mv,c)
            t2=clock()
            if len(cand)!=c or cand[-1]<0: raise RuntimeError('Underfilled candidate set')
            if direct:
                _,_,d,top=concurrent(pool,readers,raw,cand,off,(j,*norm.erp_gap))
            else:
                d=exact_distances(raw,cand,q,j,*norm.erp_gap,xy,off)
                top=cand[np.lexsort((cand,d))[:10]].tolist()
            t3=clock()
            assert len(set(cand))==c and cand.min()>=0 and cand.max()<N and q not in cand and np.isfinite(d).all()
            if q<300000:return
            actual=sum(r.nbytes for r in readers)
            aligned=actual-reads
            if direct and aligned < c*PAGE: raise RuntimeError('Missing direct reads')
            if actual> (3<<30):raise RuntimeError('Replay I/O cap')
            reads=actual
            truth=set(labels['truth'][m][rownum])
            hits=len(truth.intersection(top))
            if hits!=len(truth.intersection(cand)):raise RuntimeError((m,q,'coverage mismatch'))
            row=[q,j,arm,c,int(direct),hits,t1-t0,t2-t1,t3-t2,aligned,top,digest(cand),digest(d)]
            report['rows'].append(row)
            return row
        for j in range(4):
            for arm in ARMS:
                for c in (250,500):request(1,j,arm,c,False)
            request(2,j,ARMS[0],500,True)
        reads=sum(r.nbytes for r in readers)
        for rownum,q in enumerate(qids):
            jobs=[(j,a,c,False) for j in range(4) for a in ARMS for c in (250,500)]
            if rownum<64: jobs.extend((j,a,500,True) for j in range(4) for a in ARMS)
            rng.shuffle(jobs);seen={}
            for j,a,c,direct in jobs:
                row=request(q,j,a,c,direct)
                signature=row[10:]
                if seen.setdefault((j,a,c),signature)!=signature:raise RuntimeError('RAM/direct mismatch')
            if rownum%200==199:print(rownum+1,'queries checked',flush=True)
        assert sum(r.calls for r in readers)==(64*4*len(ARMS)+4)*500
    report['columns']='id,measure,arm,C,direct,hits,encode_ns,search_ns,refine_ns,aligned_bytes,top10,shortlist_sha256,distance_sha256'
    for medium,c in ((0,250),(0,500),(1,500)):
        for arm in ARMS:
            rows=[r for r in report['rows'] if r[2:5]==[arm,c,medium]]
            ms=[sum(r[6:9])/1e6 for r in rows]
            print(arm,medium,c,len(rows),'R',np.mean([r[5] for r in rows])*10,'mean,p95',np.mean(ms),np.percentile(ms,95),flush=True)
    save(args.out,report)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    reference(ap.parse_args().out)
