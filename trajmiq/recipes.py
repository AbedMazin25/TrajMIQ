"""Six-layer paper recipes. All commands are executed from the current directory."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

DATASETS = ('porto','geolife','tdrive','porto_1m')
MEASURES = ('hausdorff','dtw','frechet','erp')
LAYOUTS = ('structured','dense','grouped','mlp_masked','mlp','fresh_full','trajmiq_lite','no_polar')


def run(module, *args, dry=False):
    cmd = [sys.executable,'-m','trajmiq.'+module,*map(str,args)]
    print(shlex.join(cmd),flush=True)
    if not dry:
        subprocess.run(cmd,check=True)


def fresh(path):
    if os.path.lexists(path):
        raise FileExistsError(f'{path} exists. Use a fresh working directory or resume at the next stage in RUN.md.')


def prefix(ds,seed):
    return 'trajmiq_v3_porto1m_s2021' if ds=='porto_1m' else f'trajmiq_v3p2_{ds}_s{seed}'


def stage(ds,method,seed=2021,measure=None,arm=None,dry=False):
    if bool(measure)!=(method=='specialist') or bool(arm)!=(method=='layout'):
        raise ValueError('Specify --measure only for specialist and --arm only for layout')
    large = ds=='porto_1m'
    if large and (method not in ('pretrain','shared') or seed!=2021):
        raise ValueError('The Porto-1M recipe uses the shared encoder and seed 2021')
    tag = prefix(ds,seed)
    root = Path('model/checkpoints')
    s1 = root/(tag+'_s1')/'stage1_best.pt'
    inputs = [Path('data')/ds/'meta.json']
    if method!='pretrain':
        inputs.append(s1)
        if not large:
            for m in ([measure] if method=='specialist' else MEASURES):
                inputs.append(Path('data')/ds/f'dis_{m}.pkl')
    if not dry:
        for path in inputs:
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}. See RUN.md for prerequisites.')
    common = ['--dataset',ds,'--seed',seed]
    if method=='layout':
        out=Path('results/layouts')/f'{ds}_s{seed}'/arm
        if not dry:
            fresh(out)
        return run('experiments.shared_controls',*common,'--epochs',36,'--stage1',s1,
                   '--arm',arm,'--out',out,dry=dry)
    common.extend(['--trajmiq-v3','--n-layers',6,'--n-heads',4,'--d-model',256,'--d-set',128,
                   '--d-ff',768,'--embed-dim',128,'--max-len',256,'--train-end',50000 if large else 6000,
                   '--val-end',51000 if large else 7000])
    if method=='pretrain':
        name=tag+'_s1'
        flags=['--mode','stage1','--s1-epochs',65,'--s1-batch-size',96,'--s1-lr','3e-4']
    else:
        shared = method=='shared'
        name=tag+'_'+('shared' if shared else measure)
        flags=['--mode','stage2_shared' if shared else 'stage2','--metric','dtw' if shared else measure,
               '--pretrained',s1,'--s2-epochs',36,'--s2-batch-size',40,'--u-grad-cap',192,
               '--s2-k-cand',44,'--refresh-every',2,'--s2-lr-bb','1.5e-4','--s2-lr-head','4.5e-4',
               '--s2-shard-size',25000]
        if not shared:
            flags.append('--robustness')
    if not dry:
        fresh(root/name)
        fresh(Path('results/trajmiq')/name)
    run('training',*common,*flags,'--run-id',name,dry=dry)


def paper(args):
    """From an authorized raw source to a queryable shared model, without existing caches."""
    ds,seed,dry=args.dataset,args.seed,args.dry_run
    src=args.source.resolve()
    if ds=='porto_1m' and seed!=2021:
        raise ValueError('Use seed 2021 for Porto-1M')
    if not dry:
        valid_source = (src.is_dir() or src.is_file()) if ds=='porto' else (src.is_file() if ds=='porto_1m' else src.is_dir())
        if not valid_source:
            raise FileNotFoundError(f'Invalid source: {src}')
        for path in (Path('data')/ds,Path('runs')/f'{ds}_s{seed}'):
            fresh(path)
        for suffix in ('_s1','_shared'):
            for folder in ('model/checkpoints','results/trajmiq'):
                fresh(Path(folder)/(prefix(ds,seed)+suffix))
    # Dataset sampling is fixed; --seed controls model training only.
    if ds=='porto':
        if src.is_dir():
            run('recipes',ds,'prepare-porto','--source',src,dry=dry)
        else:
            run('experiments.prepare_porto_10k','--archive',src,dry=dry)
    elif ds=='porto_1m':
        run('experiments.prepare_porto_1m','--archive',src,'--n-target',1000000,
            '--min-len',15,'--max-len',300,'--seed',2021,dry=dry)
    else:
        run('experiments.prepare_'+ds,'--root',src,'--n_target',10000,'--min_len',20,
            '--max_len',500,'--gap_min',10,'--seed',2021,dry=dry)
    run('check_data',ds,dry=dry)
    if ds!='porto_1m':
        for m in MEASURES:
            run('experiments.compute_distances','--dataset',ds,'--metric',m,'--workers',args.workers,
                '--train-end',6000,dry=dry)
    for job in ('pretrain','shared'):
        stage(ds,job,seed,dry=dry)
    run('recipes',ds,'export','--seed',seed,dry=dry)
    print(f'Query after completion: python -m trajmiq query --run runs/{ds}_s{seed} --measure dtw')


def export(ds,seed):
    import shutil
    import numpy as np
    import torch
    from .pipeline import model_for, safe_json
    from .core.preprocess import load_raw_dataset, IsotropicNormalizer
    from .index import SharedIndex
    tag=prefix(ds,seed)+'_shared'
    root=Path('model/checkpoints')/tag
    out=Path('runs')/f'{ds}_s{seed}'
    fresh(out)
    ckfile=root/'stage2_shared_best.pt'
    ck=torch.load(ckfile,map_location='cpu',weights_only=True)
    norm=IsotropicNormalizer.from_dict(ck['normalizer'])
    config={k:ck[k] for k in ['d_model','d_set','n_layers','n_heads','d_ff','embed_dim','coord_only','v3_mode']}
    config['dropout']=.05
    model=model_for(norm,config)
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.eval()
    corpus=load_raw_dataset(Path('data'),ds)
    psi=np.load(root/'psi_shared.npy',allow_pickle=False)
    large = ds=='porto_1m'
    tr,va=(50000,51000) if large else (6000,7000)
    if len(corpus)!=len(psi) or ck['seed']!=seed or IsotropicNormalizer.fit_on_train(corpus,(0,tr)).preproc_hash!=norm.preproc_hash:
        raise ValueError('Mismatched corpus, checkpoint or seed')
    gates={m:model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in MEASURES}
    layout='residual' if large else 'uniform'
    index=SharedIndex.fit(psi,gates,tr,layout)
    (out/'shared').mkdir(parents=True,exist_ok=False)
    index.save(out/'index.npz')
    np.savez(out/'gallery.npz',points=corpus.flat_xyt,offsets=corpus.offsets,ids=np.arange(len(psi)).astype('U8'))
    shutil.copyfile(ckfile,out/'shared/stage2_shared_best.pt')
    safe_json(out/'config.json',dict(model=config,normalizer=norm.to_dict(),train_end=tr,val_end=va,
              seed=seed,source=ds,layout=layout))
    print('Saved',out,'bytes per block:',index.allocation)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=DATASETS)
    p.add_argument('stage',choices=['pretrain','shared','specialist','layout','export','prepare-porto'])
    p.add_argument('--seed',type=int,default=2021)
    p.add_argument('--arm',choices=LAYOUTS)
    p.add_argument('--measure',choices=MEASURES)
    p.add_argument('--source',type=Path)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if args.stage=='prepare-porto':
        import shutil
        if args.dataset!='porto' or not args.source:
            p.error('Supply porto and the trusted folder containing the original Porto-10K files')
        dest=Path('data/porto')
        fresh(dest)
        files=[args.source/name for name in ('trajs_10000.pkl','meta.json')]
        if not all(f.is_file() for f in files):
            p.error('Missing original Porto-10K files')
        if not args.dry_run:
            dest.mkdir(parents=True)
            for f in files:
                shutil.copyfile(f,dest/f.name)
    elif args.stage=='export':
        if not args.dry_run:
            export(args.dataset,args.seed)
    else:
        try:
            stage(args.dataset,args.stage,args.seed,args.measure,args.arm,args.dry_run)
        except (ValueError,FileNotFoundError,FileExistsError) as e:
            p.error(str(e))


if __name__=='__main__':
    main()
