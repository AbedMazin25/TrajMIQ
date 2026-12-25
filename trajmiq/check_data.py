"""Validate prepared inputs against the published normalizer fingerprint, not a full-file hash."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ['CUDA_VISIBLE_DEVICES']=''
from trajmiq.core.preprocess import load_raw_dataset, IsotropicNormalizer

HASH={'porto':'5827728f4d1fa32f','tdrive':'65b00919b4cadf6a','geolife':'7e8a7b0e0d771310','porto_1m':'e2175191e91dfdf2'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset',choices=HASH)
    ap.add_argument('--build-pack',action='store_true',help='Create a new local NVMe extent file for Porto-1M on Linux')
    args=ap.parse_args()
    ds=args.dataset
    large=ds=='porto_1m'
    if args.build_pack and not large:
        ap.error('--build-pack requires porto_1m')
    corpus=load_raw_dataset(Path('data'),ds)
    if corpus.n_trajs!=(1000000 if large else 10000):
        ap.error(f'Wrong trip count: {corpus.n_trajs}')
    norm=IsotropicNormalizer.fit_on_train(corpus,(0,50000 if large else 6000))
    print(ds,corpus.n_trajs,norm.preproc_hash,flush=True)
    if norm.preproc_hash!=HASH[ds]:
        ap.error(f'Expected {HASH[ds]}. Check the source version, trip order and preprocessing. Do not label this run as a replication.')
    if args.build_pack:
        from trajmiq.experiments.ssd_refine import prepare
        path=Path('results/trajmiq_ssd/porto.xy64')
        with ExitStack() as stack:
            prepare(path,True,stack,dict(preproc_hash=norm.preproc_hash,erp_gap=list(norm.erp_gap)),set(),[])
        print('Wrote',path)


if __name__=='__main__':
    main()
