#!/usr/bin/env python3
"""Matched shared-index study, not a continuation of the historical V6 runs.

Run from the repository root. Choose checkpoints using only 6000 train / 1000 validation trips.
All three scoring rules see the same raw and EMA checkpoints. Test scores are
computed only after fitting and selection. PQ codebooks never see validation/test.

Matched TrajMIQ-3/4: add --arm structured --train-measures {3,4} --select-common-three.
Both select on Hausdorff, DTW and Fréchet only. TrajMIQ-4 also reports ERP by
measure on test, never as part of the common macro. Use fresh output paths.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import faiss
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from trajmiq.core.constants import EVEN_BLOCKS_V3, ODD_BLOCKS_V3, METRIC_NAMES, METRIC_NAME_TO_ID
from trajmiq.core.eval import _make_quiet_pq, encode_trips
from trajmiq.core.head import TrajMIQModel, MeasureGateBank
from trajmiq.core.stage2 import shared_validation_gt, train_stage2_shared
from trajmiq.training import prepare_or_load_dataset_cache, load_gt_distance_matrix
from trajmiq.experiments.equal_budget import lookup_select, true_neighbors

TRAIN, VAL, N = 6000, 7000, 10000
COMMON_THREE = ('hausdorff', 'dtw', 'frechet')
# SHA-256 of the archived full-model initializations; their 12-digit SHA-1
# prefixes also match the active-budget reports used by Table 4.
CONTROL_S1_2021 = {
    'porto': '95eb47aab1ccb8b9dc4f80e9de52e66bc8f101eaf36381a5e20bc232b8b82fcd',
    'geolife': 'c299b5496ba27c14fe0a51baa504b068583a178929a23061e299a170a5113d30',
    'tdrive': '9bcba5186d9b071d94d9607203fde062b8d83fd49c7ad015f412dd0be8b04f0f',
}
MLP_ARMS = ('mlp', 'mlp_masked')
LITE_ARMS = ('trajmiq_lite', 'fresh_full')
ARMS = ('structured', 'dense', 'grouped', 'free_gates', 'dense_free', 'no_polar') + MLP_ARMS + LITE_ARMS


class UnmaskedGates(MeasureGateBank):
    """Remove BOTH the independent block mask and channel mask."""
    def get_gates(self, metric):
        return F.softplus(self.raw_block_gates[metric].float()), F.softplus(self.raw_global_scale[metric].float())


class MixingHead(nn.Module):
    """Start at identity; never insert a bias into a reversal-odd coordinate."""
    def __init__(self, original, grouped):
        super().__init__()
        self.orig_head = original
        self.mix = nn.Parameter(torch.eye(128))
        groups = [0 if b in EVEN_BLOCKS_V3 else 1 if b in ODD_BLOCKS_V3 else 2 for b in range(16)]
        assert (groups.count(0), groups.count(1), groups.count(2)) == (10, 5, 1)
        group = torch.tensor(groups).repeat_interleave(8)
        allowed = group[:, None] == group[None, :]
        self.register_buffer('allowed', (allowed if grouped else torch.ones_like(allowed)).float())

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__('orig_head'), name)

    def forward(self, *args, **kwargs):
        psi, _ = self.orig_head(*args, **kwargs)
        with torch.amp.autocast('cuda', enabled=False):
            z = F.linear(psi.float(), self.mix * self.allowed)
        return z, list(z.split(8, dim=-1))


def setup(ck, norm, arm, metrics=METRIC_NAMES):
    if ck['normalizer']['preproc_hash'] != norm.preproc_hash or tuple(ck['normalizer']['train_range']) != (0, TRAIN):
        raise ValueError('Stage-1 and local training data differ')
    if not (ck['v3_mode'] and ck['coord_only'] and ck['n_layers'] == 6 and ck['embed_dim'] == 128 and ck['use_stiefel_qr']):
        raise ValueError('Expected the full six-layer coordinate-only checkpoint')
    model = TrajMIQModel(**{k: ck[k] for k in ('d_model','d_set','n_layers','n_heads','d_ff','embed_dim','coord_only','v3_mode')},
                       r_clip=norm.r_clip, l0_scale=norm.l0_scale, l_arc0_scale=norm.l_arc0_scale,
                       t0_scale=norm.t0_scale, v0_scale=norm.v0_scale, erp_gap_iso=tuple(norm.erp_gap_iso))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.retract_all_stiefel()
    if arm == 'no_polar':
        # Start from identical pretrained matrices. Only stage 2 is unconstrained.
        model.head.use_stiefel_qr = False
        for frame in model.head.stiefel_modules():
            frame.use_qr = False
    if arm in ('dense', 'grouped', 'dense_free'):
        model.head = MixingHead(model.head, grouped=arm == 'grouped')
    if arm in MLP_ARMS:
        from trajmiq.experiments.dense_baseline import install_dense_head
        budget = sum(p.numel() for p in model.head.parameters())
        model = install_dense_head(model, masked=arm == 'mlp_masked', seed=ck['seed'])
        actual = sum(p.numel() for p in model.head.parameters())
        if abs(actual - budget) > .01 * budget:
            raise ValueError(f'Readout parameter budget differs by more than 1%: {actual} vs {budget}')
        print('Dense readout parameters:', actual, 'reference:', budget, flush=True)
    if arm == 'trajmiq_lite':
        from trajmiq.experiments.lite_head import install_lite_head
        budget = sum(p.numel() for p in model.head.parameters())
        model = install_lite_head(model, seed=ck['seed'])
        actual = sum(p.numel() for p in model.head.parameters())
        if abs(actual - budget) > .01 * budget:
            raise ValueError(f'TrajMIQ-Lite parameter budget differs by more than 1%: {actual} vs {budget}')
        print('TrajMIQ-Lite parameters:', actual, 'reference:', budget, flush=True)
    if arm == 'fresh_full':
        from trajmiq.experiments.lite_head import install_fresh_full_head
        budget = sum(p.numel() for p in model.head.parameters())
        model = install_fresh_full_head(model, norm, seed=ck['seed'])
        actual = sum(p.numel() for p in model.head.parameters())
        if actual != budget:
            raise ValueError(f'Fresh-Full parameter count mismatch: {actual} vs {budget}')
        print('Fresh-Full parameters:', actual, 'reference:', budget, flush=True)
    if arm in ('free_gates', 'dense_free', 'mlp'):
        gates = UnmaskedGates(coord_only=True, v3_mode=True)
        gates.load_state_dict(model.gates.state_dict(), strict=True)
        for m in METRIC_NAMES:
            gates.get_channel_mask(m).fill_(1.)
        model.gates = gates
    frames = model.head.stiefel_modules()
    if arm in MLP_ARMS or arm == 'trajmiq_lite':
        assert not frames and not any('u_raw' in k for k in model.head.state_dict())
    else:
        assert frames and all(f.use_qr == (arm != 'no_polar') for f in frames)
    active = {m:int(torch.count_nonzero(model.gates.get_effective_channel_weights(m))) for m in metrics}
    expected = (128,128,128,128) if isinstance(model.gates, UnmaskedGates) else (80,127,120,128)
    if model.disable_measure_gates or any(active[m] != expected[METRIC_NAME_TO_ID[m]] for m in metrics):
        raise ValueError(f'Unexpected active channels: {active}')
    print('Verified arm:', arm, 'active:', active, 'retracted frames:', sum(f.use_qr for f in frames), flush=True)
    return model


@torch.no_grad()
def score(model, store, device, stop, truth, macro_metrics=METRIC_NAMES, qat_book=None):
    start = TRAIN if stop == VAL else VAL
    psi, _ = encode_trips(model, store, device=device, indices=np.arange(stop),
                              return_unweighted_psi=True, batch_size=96)
    if not np.isfinite(psi).all():
        raise ValueError('Nonfinite embeddings')
    if qat_book is not None:
        centers = np.ascontiguousarray(qat_book, dtype=np.float32).reshape(16, 256, 8)
        codes = np.empty((stop, 16), dtype=np.uint8)
        for b in range(16):
            xb = psi[:, b * 8:(b + 1) * 8]
            cb = centers[b]
            d2 = np.sum(xb * xb, axis=1, keepdims=True) + np.sum(cb * cb, axis=1)[None, :] - 2.0 * (xb @ cb.T)
            codes[:, b] = np.argmin(d2, axis=1).astype(np.uint8)
    else:
        index = _make_quiet_pq(faiss,128,16,8)
        index.train(psi[:TRAIN])
        codes = index.sa_encode(psi)
        centers = faiss.vector_to_array(index.pq.centroids).reshape(16,256,8)
    if codes.shape != (stop,16) or codes.dtype != np.uint8:
        raise ValueError('Expected one shared 16-byte PQ code per trajectory')
    results = {}
    for m in truth:
        w = model.gates.get_effective_channel_weights(m).detach().cpu().numpy()
        z = np.ascontiguousarray(psi * w.reshape(-1))
        flat = faiss.IndexFlatL2(128)
        flat.add(z)
        fp = flat.search(z[start:],11)[1]
        fp = np.stack([row[row!=q][:10] for q,row in enumerate(fp,start)])
        cand = []
        for lo in range(start,stop,64):
            diff = psi[lo:min(stop,lo+64)].reshape(-1,16,1,8) - centers[None]
            lut = (diff**2 * w[None,:,None,:]**2).sum(axis=-1)
            if not np.isfinite(lut).all():
                raise ValueError('Nonfinite LUT')
            cand.append(lookup_select(codes,lut,lo,250))
        candidates = np.concatenate(cand)
        def hits(a):
            return (a[:,:,None]==truth[m][:,None,:]).any(axis=2).sum(axis=1)/10
        # With identical raw distance/ID ordering, reranking recall is coverage.
        results[m] = {'fp32':hits(fp), 'pq16':hits(candidates[:,:10]), 'refined':hits(candidates)}
    macro = {k:float(np.mean([results[m][k] for m in macro_metrics])) for k in ('fp32','pq16','refined')}
    return macro, results


def validation_truth(gts):
    truth = {}
    for m, matrix in gts.items():
        assert matrix.shape == (VAL-TRAIN,VAL)
        a = matrix.copy()
        a[np.arange(VAL-TRAIN),np.arange(TRAIN,VAL)] = np.inf
        truth[m] = np.argsort(a,axis=1,kind='stable')[:,:10].copy()
    return truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=ARMS, required=True)
    ap.add_argument('--dataset',choices=('porto','tdrive','geolife'),required=True)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--stage1',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--epochs',type=int,default=36)
    ap.add_argument('--train-measures',type=int,choices=(3,4),help='Matched structured study: train without/with ERP')
    ap.add_argument('--select-common-three',action='store_true',help='Select and report macros on the three non-ERP measures')
    ap.add_argument('--qat-pq',action='store_true',help='Enable tied-encoder hard-ADC straight-through QAT-PQ after 2-epoch warmup')
    ap.add_argument('--check',action='store_true',help='Verify initial state and run validation path only')
    ap.add_argument('--paired-stage1-sha256',help='Pin both common-measure runs to the same locally trained Stage 1 file')
    args = ap.parse_args()
    matched = args.train_measures is not None or args.select_common_three
    if matched:
        if args.arm != 'structured' or not args.select_common_three or args.train_measures is None:
            ap.error('Use --arm structured --train-measures {3,4} --select-common-three together')
        if args.epochs != 36 or args.seed != 2021 or args.dataset not in CONTROL_S1_2021:
            ap.error('Matched study requires 36 epochs and the archived seed-2021 control initialization')
        if int(os.environ.get('WORLD_SIZE', '1')) != 1:
            ap.error('Run each matched arm in a single process, not under DDP')
    train_metrics = COMMON_THREE if args.train_measures == 3 else METRIC_NAMES
    selection_metrics = COMMON_THREE if matched else METRIC_NAMES
    if args.out.exists(): raise FileExistsError(args.out)
    if args.epochs < 1: raise ValueError('Need positive epoch count')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    faiss.omp_set_num_threads(1)
    ckhash = hashlib.sha256(args.stage1.read_bytes()).hexdigest()
    if matched and ckhash != (args.paired_stage1_sha256 or CONTROL_S1_2021[args.dataset]):
        raise ValueError('Stage-1 SHA-256 differs from the archived structured control')
    ck = torch.load(args.stage1,map_location='cpu',weights_only=False)
    if ck['seed'] != args.seed: raise ValueError('Wrong initialization seed')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.check: raise RuntimeError('No GPU visible')
    if matched:
        # The generic loader builds missing data caches. Require the existing one here.
        cache = Path('data')/args.dataset/f'trajmiq_v26_t{TRAIN}_L256_coord'
        for filename in ('normalizer.json','compacted_L256.npz','coord_transport_128.npy'):
            if not (cache/filename).is_file(): raise FileNotFoundError(cache/filename)
    corpus, norm, store, _ = prepare_or_load_dataset_cache(args.dataset, Path('data'), TRAIN)
    if corpus.n_trajs != N or len(store) != N: raise ValueError('Expected the full 10K corpus')
    model = setup(ck,norm,args.arm,train_metrics).to(device)
    args.out.mkdir(parents=True,exist_ok=False)
    recipe = dict(anchors_per_metric=10,u_grad_cap=128,k_candidates=44,refresh_every=2,
                  lr_backbone=1.5e-4,lr_head=4.5e-4)
    meta = dict(dataset=args.dataset,arm=args.arm,seed=args.seed,epochs=args.epochs,
                stage1_sha256=ckhash,stage1_epoch=ck['epoch'],preproc_hash=norm.preproc_hash,
                train_end=TRAIN,val_end=VAL,gradient_cap=recipe['u_grad_cap'],anchors_per_metric=recipe['anchors_per_metric'],
                active={m:int(model.gates.get_effective_channel_weights(m).count_nonzero()) for m in train_metrics})
    if matched:
        meta.update(train_measures=args.train_measures,select_common_three=True,check_only=args.check,
                    test_end=N,n_layers=ck['n_layers'],embed_dim=ck['embed_dim'],pq_bytes=16,coverage_depth=250,
                    recipe=recipe,device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu')
        for scope,metrics in (('train',train_metrics),('selection',selection_metrics),
                              ('evaluated',selection_metrics if args.check else train_metrics)):
            meta[scope+'_metrics'] = list(metrics)
            meta[scope+'_metric_ids'] = [METRIC_NAME_TO_ID[m] for m in metrics]
    (args.out/'protocol.json').write_text(json.dumps(meta,indent=2))
    print('Protocol:',meta,'device:',device,flush=True)
    if args.check:
        # Validate checkpoint reload, forward, backward, EMA copy and selection logic before long fits.
        probe=copy.deepcopy(model)
        probe.load_state_dict(model.state_dict(),strict=True)
        batch={k:torch.from_numpy(v).to(device) for k,v in store.collate_indices([0,1,2,3]).items()}
        z,blocks,_=probe(batch['p_tilde'],batch['ch3'],batch['kin'],batch['scalars'],batch['mask'],
                         metric=None if matched else 'dtw',p_iso=batch['p_iso'],m_trap=batch['m_trap'],
                         raw_mbr_iso=batch['raw_mbr_iso'],raw_b14=batch['raw_b14'])
        if matched or args.arm in LITE_ARMS:
            losses = [probe.gates.apply(blocks,metric=m).square().mean() for m in train_metrics]
            torch.stack(losses).mean().backward()
            for m,p in probe.gates.raw_block_gates.items():
                if (p.grad is not None) != (m in train_metrics) or (p.grad is not None and not p.grad.isfinite().all()):
                    raise ValueError(f'Unexpected gate gradient for {m}')
        else:
            z.square().mean().backward()
        if args.arm in MLP_ARMS or args.arm == 'trajmiq_lite':
            def live(p):
                return p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            assert all(live(p) for p in probe.head.parameters())
            assert any(live(p) for p in probe.backbone.set_branch.parameters())
            assert any(live(p) for p in probe.backbone.layers.parameters())
        if args.arm in LITE_ARMS:
            # Verify exact Z2 Hausdorff reversal invariance on real trajectories!
            probe.eval()
            with torch.no_grad():
                bf = {k:torch.from_numpy(v).to(device) for k,v in store.collate_indices([0,1,2,3], reverse=False).items()}
                br = {k:torch.from_numpy(v).to(device) for k,v in store.collate_indices([0,1,2,3], reverse=True).items()}
                zf,_,_ = probe(bf['p_tilde'],bf['ch3'],bf['kin'],bf['scalars'],bf['mask'],metric='hausdorff',
                               p_iso=bf['p_iso'],m_trap=bf['m_trap'],raw_mbr_iso=bf['raw_mbr_iso'],raw_b14=bf['raw_b14'])
                zr,_,_ = probe(br['p_tilde'],br['ch3'],br['kin'],br['scalars'],br['mask'],metric='hausdorff',
                               p_iso=br['p_iso'],m_trap=br['m_trap'],raw_mbr_iso=br['raw_mbr_iso'],raw_b14=br['raw_b14'])
                rev_err = float((zf - zr).norm(dim=-1).max().item())
                print('Exact Hausdorff reversal L2 max err:', rev_err, flush=True)
                if rev_err > 1e-5:
                    raise ValueError(f'Hausdorff reversal invariance violated: {rev_err}')
        if isinstance(probe.head,MixingHead):
            grad=probe.head.mix.grad
            assert grad.isfinite().all() and grad.abs().sum()>0 and not grad[probe.head.allowed==0].count_nonzero()
        if matched:
            gt=validation_truth(shared_validation_gt(corpus,store,np.arange(TRAIN,VAL),np.arange(VAL),selection_metrics))
        else:
            gt={m:true_neighbors(load_gt_distance_matrix(args.dataset,m,Path('data')),TRAIN,VAL) for m in selection_metrics}
        print('CHECK PASS', score(model,store,device,VAL,gt,selection_metrics)[0],flush=True)
        return
    val_truth = None
    best = {}
    selection_count = 0
    def observe(epoch,kind,candidate,gts):
        nonlocal val_truth, selection_count
        if tuple(gts) != selection_metrics: raise ValueError('Unexpected validation measures')
        if val_truth is None:val_truth=validation_truth(gts)
        book = getattr(candidate, '_qat_book', None) if args.qat_pq else None
        if args.qat_pq and epoch < 4:
            # Skip pre-QAT warmup epoch 1 for QAT selection so selected checkpoint is strictly a QAT-trained model+book!
            return
        macro,_=score(candidate,store,device,VAL,val_truth,selection_metrics,qat_book=book)
        selection_count += 1
        row=dict(epoch=epoch,kind=kind,macro=macro)
        with (args.out/'validation.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        for key,value in macro.items():
            if key not in best or value>best[key]['macro'][key]:
                best[key]=row
                tmp=args.out/f'{key}.tmp'
                ckpt_payload = dict(**meta,epoch=epoch,kind=kind,selection=key,validation_macro=macro,
                                    model_state_dict=candidate.state_dict())
                if book is not None:
                    ckpt_payload['qat_book'] = torch.from_numpy(np.ascontiguousarray(book, dtype=np.float32))
                torch.save(ckpt_payload,tmp)
                tmp.replace(args.out/f'{key}.pt')
        print('Selection:',row,flush=True)
    started=time.monotonic()
    train_stage2_shared(model,corpus,store,(0,TRAIN),(TRAIN,VAL),args.out/'training',device,
                        stage1_ckpt_hash=ckhash,epochs=args.epochs,seed=args.seed,**recipe,
                        train_metrics=train_metrics,selection_metrics=selection_metrics,
                        validation_observer=observe,qat_pq=args.qat_pq)
    meta['training_including_selection_sec']=time.monotonic()-started
    if set(best) != {'fp32','pq16','refined'}: raise RuntimeError('Incomplete selection')
    final = json.loads((args.out/'training'/'stage2_shared_history.json').read_text())[-1]
    if final['effective_gradient_cap'] != recipe['u_grad_cap']:
        raise RuntimeError('Live gradient budget differs from the layout protocol')
    if matched:
        if (final['epoch'] != args.epochs or final['train_metrics'] != list(train_metrics)
                or final['selection_metrics'] != list(selection_metrics) or tuple(final['oracle_calls']) != train_metrics
                or final['attempted_steps'] != args.epochs * TRAIN // recipe['anchors_per_metric']
                or final['anchors_seen_per_metric'] != args.epochs * TRAIN or selection_count != 38):
            raise RuntimeError('Unexpected training or validation budget; not opening test labels')
        for key in ('oracle_calls','attempted_steps','optimizer_steps','anchors_seen_per_metric',
                    'effective_gradient_cap','candidate_pool','candidates_per_anchor'):
            meta[key] = final[key]
        meta['selection_candidates'] = selection_count
        meta['anchor_measure_rows'] = final['anchors_seen_per_metric'] * len(train_metrics)
        print('Training budget:',meta,flush=True)
    (args.out/'selection.json').write_text(json.dumps(best,indent=2,allow_nan=False))
    test_started=time.monotonic()
    truth={m:true_neighbors(load_gt_distance_matrix(args.dataset,m,Path('data')),VAL,N) for m in train_metrics}
    test={}
    for key,row in best.items():
        saved=torch.load(args.out/f'{key}.pt',map_location='cpu',weights_only=True)
        if matched and (saved['selection'] != key or saved['epoch'] != row['epoch'] or saved['kind'] != row['kind']
                        or saved['validation_macro'] != row['macro'] or saved['stage1_sha256'] != ckhash
                        or saved['train_metrics'] != list(train_metrics) or saved['selection_metrics'] != list(selection_metrics)):
            raise RuntimeError(f'Selection/checkpoint mismatch: {key}')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        q_bk = saved['qat_book'].numpy() if 'qat_book' in saved else None
        macro,results=score(model,store,device,N,truth,selection_metrics,qat_book=q_bk)
        test[key]=dict(validation=row,macro=macro,by_metric={m:{k:float(v.mean()) for k,v in scores.items()} for m,scores in results.items()})
        arrays = {f'{m}_{k}':v for m,scores in results.items() for k,v in scores.items()}
        if matched: arrays['query_ids'] = np.arange(VAL,N,dtype=np.int64)
        np.savez_compressed(args.out/f'{key}_test.npz',**arrays)
    if matched: meta['test_sec'] = time.monotonic()-test_started
    (args.out/'summary.json').write_text(json.dumps(dict(protocol=meta,test=test),indent=2,allow_nan=False))
    print('CONTROL COMPLETE',test,flush=True)

if __name__=='__main__':main()
