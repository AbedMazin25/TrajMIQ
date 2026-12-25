#!/usr/bin/env python3
"""Freeze the actual nine first stages, and compare two ways to spend seven bytes.
Use the same centered feature scaling and the same query IDs, with no screening.
"""
from pathlib import Path
import hashlib, json, os, sys
os.environ['CUDA_VISIBLE_DEVICES']=''
for name in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
from trajmiq.experiments.residual_student import fit_rd_rq16_on_train
from trajmiq.experiments.development_benchmark import fit_1byte
from trajmiq.experiments.teacher_vectors import load_v3_porto1m
from trajmiq.experiments.paired_replay import save,digest,METRICS,ids
from trajmiq.experiments.equal_budget import lookup_select
from trajmiq.experiments import landmark_million as lm,matched_requests as req
import numpy as np


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,default=Path('results/trajmiq_r10/paired.json'),help='Timed replay or --teacher-only gallery output')
    parser.add_argument('--out',type=Path,default=Path('results/trajmiq_r10/allocation.json'))
    args=parser.parse_args()
    req.single_thread_cpu()
    out=args.out
    if out.exists():raise FileExistsError(out)
    manifest=Path('results/trajmiq_r9/labels.json'); ref=json.loads(manifest.read_text());live=json.loads(args.index.read_text())
    assert ids().tolist()==ref['qids'] and live['manifest']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    corpus=lm.load_raw_dataset(Path('data/porto_1m'));norm=lm.IsotropicNormalizer.fit_on_train(corpus,(0,50000))
    model,psi,gates,_=load_v3_porto1m(Path('model/checkpoints/trajmiq_v3_porto1m_s2021_shared'),norm)
    mean,scale,x,alloc,stages,decoded=fit_rd_rq16_on_train(psi,gates)
    active=[b for b,v in enumerate(alloc) if v];assert active==[0,1,6,7,8,9,12,14,15]
    first=np.ascontiguousarray(np.column_stack([stages[b][0][0] for b in active]))
    extra=np.ascontiguousarray(np.column_stack([c for b in active for c,_ in stages[b][1:]]))
    assert [digest(first),digest(extra)]==live['hashes'][:2]
    all_first=[];books=[];distortion=[]
    for b in range(16):
        xb=x[:,8*b:8*b+8];c,book=stages[b][0] if stages[b] else fit_1byte(xb[:50000],xb,2021)
        all_first.append(c);books.append(book)
        v=xb[:50000].astype(np.float64)
        def mse(z):return float(np.mean(np.sum(z*z,axis=1)))
        distortion.append([mse(v),mse(v-book[c[:50000]]),mse(v-decoded[:50000,b*8:b*8+8])])
    codes=np.ascontiguousarray(np.column_stack(all_first)); books=np.stack(books)
    result=dict(manifest=live['manifest'],alloc=alloc,first=digest(first),corrections=digest(extra),uniform=digest(codes),distortion=distortion,hits={})
    for m in METRICS:
        weights=(gates[m]/scale).reshape(16,1,8);hits={'nine':[],'uniform':[]}
        for qi,truth in zip(ref['qids'],ref['truth'][m]):
            lut=np.sum((weights*(x[qi].reshape(16,1,8)-books))**2,axis=-1,dtype=np.float32)
            for key,C,L in [('nine',first,lut[active]),('uniform',codes,lut)]:
                row=lookup_select(C,L[None],qi,500)[0];assert len(set(row))==500 and qi not in row
                hits[key].append([len(set(row[:d]).intersection(truth)) for d in (10,250,500)])
        result['hits'][m]=hits
        print(m,{k:np.mean(v,axis=0)*10 for k,v in hits.items()},flush=True)
    print('training distortion',np.sum(distortion,axis=0),'including omitted blocks in uniform',np.sum([v[1] for i,v in enumerate(distortion) if not alloc[i]]))
    save(out,result)

if __name__=='__main__':main()
