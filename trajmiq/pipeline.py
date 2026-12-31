"""Train a shared encoder, build a real index and evaluate new queries without paper artifacts."""
import csv
import hashlib
import json
import random
from pathlib import Path

import faiss
import numpy as np
import torch

from .core.constants import METRIC_NAMES
from .core.eval import encode_trips
from .core.exact_bnb import metric2d_ieee
from .core.head import TrajMIQModel
from .core.preprocess import RawTrajectoryCorpus, CompactedTrajectoryStore, IsotropicNormalizer
from .core.stage1 import train_stage1
from .core.stage2 import train_stage2_shared
from .index import SharedIndex


def make_example(path, seed):
    """Generate observations of 24 routes, including reverse trips and sampling variation."""
    rng = np.random.default_rng(seed)
    routes = rng.normal(size=(24, 4, 2)) * [0.01, 0.006]
    with path.open('x', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(('trip_id','lon','lat'))
        for i in range(480):
            start, direction, bend, wiggle = routes[i % len(routes)]
            t = np.linspace(0, 1, int(rng.integers(14, 31)))[:,None]
            x = start + direction*t + bend*np.sin(np.pi*t) + .3*wiggle*np.sin(2*np.pi*t)
            x += rng.normal(0, .0004, size=x.shape)
            if rng.integers(2):
                x = x[::-1]
            writer.writerows((i,lon,lat) for lon,lat in x)


def read_csv(path):
    groups = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'trip_id','lon','lat'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV needs trip_id,lon,lat; points must appear in traversal order')
        for row in reader:
            try:
                name = row['trip_id'].strip()
                lon,lat = float(row['lon']),float(row['lat'])
                if not (name and -180 <= lon <= 180 and -90 <= lat <= 90):
                    raise ValueError('invalid ID or coordinates')
            except (ValueError, TypeError, AttributeError) as ex:
                raise ValueError(f'Invalid trip or coordinates on line {reader.line_num}') from ex
            groups.setdefault(name,[]).append((lon,lat))
    if not groups or any(len(t)<2 for t in groups.values()):
        raise ValueError('Each trip must contain at least two points')
    return list(groups),[np.asarray(t,dtype='d') for t in groups.values()]


def model_for(norm, config):
    return TrajMIQModel(**config, r_clip=norm.r_clip, l0_scale=norm.l0_scale,
                       l_arc0_scale=norm.l_arc0_scale, t0_scale=norm.t0_scale,
                       v0_scale=norm.v0_scale, erp_gap_iso=tuple(norm.erp_gap_iso))


def safe_json(path, data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write('\n')


def train(args):
    out = args.out
    if out.exists() or out.is_symlink():
        raise ValueError(f'{out} already exists. Choose a fresh --out directory.')
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable. Use --device cpu or install the appropriate CUDA wheel.')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    faiss.omp_set_num_threads(1)
    src = args.csv
    if src is None:
        out.mkdir(parents=True)
        src = out/'trips.csv'
        make_example(src,args.seed)
    names,trips = read_csv(src)
    n = len(trips)
    tr,va = 8*n//10,9*n//10
    if tr < 256:
        raise ValueError(f'Need at least 320 trips for an 80% training split with 256 centroids; got {n}')
    if args.csv is not None:
        out.mkdir(parents=True)
    print(f'Input: {n} trips. Train {tr}, validation {va-tr}, test {n-va}. Device: {device}',flush=True)
    corpus = RawTrajectoryCorpus.from_traj_list(trips, dataset='custom',
        split={'train':(0,tr),'val':(tr,va),'test':(va,n)})
    norm = IsotropicNormalizer.fit_on_train(corpus,(0,tr))
    store = CompactedTrajectoryStore.build_from_trajs(corpus,norm,max_len=256,coord_only=True)
    config = dict(d_model=64,d_set=32,n_layers=2,n_heads=4,d_ff=128,embed_dim=128,
                  dropout=.05,coord_only=True,v3_mode=True)
    model = model_for(norm,config).to(device)
    common = dict(store=store,train_range=(0,tr),val_range=(tr,va),device=device,seed=args.seed)
    print('1/4  Pretraining from random weights',flush=True)
    s1 = train_stage1(model=model,**common,out_dir=out/'pretrain',epochs=args.pretrain_epochs,
                      batch_size=32,lr=3e-4)
    checkpoint = torch.load(s1, map_location=device, weights_only=True)
    model = model_for(norm,config).to(device)
    model.load_pretrained_stage1(checkpoint['model_state_dict'],ckpt_v3_mode=True)
    print('2/4  Training the shared model on four measures',flush=True)
    s2 = train_stage2_shared(model=model,corpus=corpus,**common,out_dir=out/'shared',
          stage1_ckpt_hash=hashlib.sha256(s1.read_bytes()).hexdigest(), epochs=args.rank_epochs,
          anchors_per_metric=8,u_grad_cap=64,k_candidates=24,refresh_every=1)
    model.load_state_dict(torch.load(s2,map_location=device,weights_only=True)['model_state_dict'])
    model.eval()
    print('3/4  Encoding the gallery and fitting 16 bytes per trip',flush=True)
    vectors,_ = encode_trips(model,store,device,metric='dtw',batch_size=64,return_unweighted_psi=True)
    gates = {m:model.gates.get_effective_channel_weights(m).detach().cpu().numpy().ravel() for m in METRIC_NAMES}
    index = SharedIndex.fit(vectors,gates,tr,args.layout)
    index.save(out/'index.npz')
    print(f'Codes: {index.codes.shape}, {index.codes.nbytes} bytes. Bytes by block: {index.allocation}',flush=True)
    np.savez(out/'gallery.npz',points=corpus.flat_xyt,offsets=corpus.offsets,ids=np.asarray(names))
    safe_json(out/'config.json',dict(model=config,normalizer=norm.to_dict(),train_end=tr,
              val_end=va,seed=args.seed,pretrain_epochs=args.pretrain_epochs,rank_epochs=args.rank_epochs,
              layout=args.layout,source='generated' if args.csv is None else 'csv'))
    print('4/4  Comparing held-out queries with exhaustive trajectory distances',flush=True)
    qids = list(range(va, min(n,va+args.queries)))
    points = [np.ascontiguousarray(x[:,:2],dtype='d') for x in corpus]
    metrics = {}
    for mid,m in enumerate(METRIC_NAMES):
        direct = refined = 0
        for q in qids:
            candidates = index.search(vectors[q],m,depth=50,exclude=q)
            distances = np.array([metric2d_ieee(points[q],x,mid,*norm.erp_gap) for x in points])
            distances[q] = np.inf
            truth = set(np.argsort(distances,kind='stable')[:10])
            reranked = candidates[np.lexsort((candidates,distances[candidates]))[:10]]
            direct += len(truth.intersection(candidates[:10]))
            refined += len(truth.intersection(reranked))
        metrics[m] = {'direct_recall_at_10':direct/(10*len(qids)), 'refined_recall_at_10':refined/(10*len(qids))}
        print(f'{m:10} recall@10: direct {direct/(10*len(qids)):.2%}, refined {refined/(10*len(qids)):.2%}')
    safe_json(out/'metrics.json',dict(queries=len(qids),gallery=n,depth=50,code_bytes=index.codes.nbytes,
              allocation=index.allocation,measures=metrics))
    print(f'Saved model, index, gallery and evaluation to {out}. Example query ID: {names[va]}')


def query(args):
    run = args.run
    cfg = json.loads((run/'config.json').read_text())
    norm = IsotropicNormalizer.from_dict(cfg['normalizer'])
    index = SharedIndex.load(run/'index.npz')
    with np.load(run/'gallery.npz',allow_pickle=False) as data:
        xy,offsets,names = data['points'],data['offsets'],data['ids'].tolist()
    if len(names)!=len(index.codes) or len(offsets)!=len(names)+1:
        raise ValueError('Mismatched gallery and index')
    def points(i):
        return np.ascontiguousarray(xy[offsets[i]:offsets[i+1],:2],dtype='d')
    if args.csv is not None:
        ids,trips = read_csv(args.csv)
        if len(ids)!=1:
            raise ValueError('Provide one trip for an external query')
        raw = trips[0]
        qid = ids[0]
        exclude = None
    else:
        qid = args.id if args.id is not None else names[cfg['val_end']]
        if qid not in names:
            raise ValueError(f'Unknown gallery ID: {qid}')
        exclude = names.index(qid)
        raw = points(exclude)
    if args.k>args.depth:
        raise ValueError('k must not exceed the candidate depth')
    device = torch.device('cpu')
    model = model_for(norm,cfg['model'])
    ckpt = torch.load(run/'shared/stage2_shared_best.pt',map_location=device,weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    store = CompactedTrajectoryStore.build_from_trajs([raw],norm,max_len=256,coord_only=True)
    vec,_ = encode_trips(model,store,device,metric='dtw',return_unweighted_psi=True)
    queries = METRIC_NAMES if args.measure=='all' else [args.measure]
    results = {}
    for m in queries:
        shortlist = index.search(vec[0],m,args.depth,exclude)
        mid = METRIC_NAMES.index(m)
        values = np.array([metric2d_ieee(raw,points(i),mid,*norm.erp_gap) for i in shortlist])
        results[m] = [{'trip_id':names[shortlist[j]],'distance':float(values[j])}
                      for j in np.lexsort((shortlist,values))[:args.k]]
    print(json.dumps(dict(query_id=qid,candidates=args.depth,neighbors=results),indent=2,allow_nan=False))
