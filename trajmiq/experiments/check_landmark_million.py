#!/usr/bin/env python3
"""Independent landmark cross-check: decode gallery scores, select by partition.
No training, checkpoint choice, learned scoring kernel or parameter search.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import argparse

from trajmiq.experiments import landmark_budget as ref
from trajmiq.experiments.landmark_labels import OFFSET_SHA, TEST_START as START, N
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if os.path.lexists(args.out):ap.error('Need fresh output')
    data=Path('results/trajmiq_r5')
    payload=(data/'ram/test.json').read_bytes(); run=json.loads(payload)
    fit=json.loads((data/'landmark_fit/fit.json').read_text())
    pivots=np.array(fit['candidates'][fit['source']]['pivots'],np.float32)
    books=np.array(fit['books'],np.float32)
    codes=np.load(data/'landmark_fit/codes.npy',allow_pickle=False)
    ref.check(codes.shape==(N,16) and ref.digest(codes)==fit['code_sha'],'Code identity')
    corpus=ref.load_raw_dataset(Path('data/porto_1m'))
    ref.check(ref.digest(corpus.offsets)==OFFSET_SHA,'Corpus identity')
    qids=list(range(START,N));ref.check(run['query_ids']==qids,'Expected all 200 benchmark IDs')
    # Compute each held-out feature independently with broadcasting, not the JIT builder.
    phi=np.zeros((N,12),np.float32);end=np.zeros((N,4),np.float64)
    for i in qids:
        p=corpus.get_traj(i)[:,:2].astype(np.float32)
        phi[i]=np.sqrt(np.min(np.sum((p[:,None,:]-pivots[None,:,:])**2,axis=2),axis=0))
        end[i]=np.concatenate([p[0],p[-1]])
        for j,x in enumerate(np.r_[phi[i],end[i]]):
            ref.check(np.abs(books[j].astype(np.float64)-x).argmin()==codes[i,j], 'Independently reconstructed code differs')
    rows={(r['qid'],r['metric'],r['depth']):r for r in run['rows'] if r['method']=='landmarks'}
    checked=0; depths=run['metadata']['depths']
    for start in range(START,N,4):
        for ordered in (False,True):
            scores=ref.scan(phi,end,codes,books,ordered,start,start+4,N)
            for q,row in enumerate(scores,start):
                pred=ref.top(row,q,1000)
                for metric in (('dtw','frechet') if ordered else ('hausdorff',)):
                    for depth in depths:
                        x=rows[q,metric,depth];subset=pred[:depth or 10];truth=run['gt'][metric][q-START]
                        ref.check(ref.digest(subset)==x['candidates_sha'] and len(set(subset)&set(truth))==x['covered'],
                                  f'Prefix changed: {q} {metric} {depth}')
                        checked+=1
    ref.check(checked==len(rows)==200*3*len(depths),'Incomplete check')
    result={'checked_candidates':checked,'queries':len(qids),'depths':depths,'source_sha256':hashlib.sha256(payload).hexdigest(),
            'scope':'Independent query minima and endpoint calculation. Verified self-code assignments. Explicit scalar-decode L-infinity and endpoint scores, partition plus ID sort, all rankings through depth 1000 identical to the timed LUT/heap implementation.'}
    with args.out.open('x') as f:json.dump(result,f)
    print('LANDMARK VERIFY COMPLETE',result,flush=True)


if __name__=='__main__':main()
