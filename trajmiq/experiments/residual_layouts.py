"""Frozen 10K models: compare two training-only quantizers using the same direct score and top-C rule."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
from pathlib import Path
import faiss,numpy as np,torch
from trajmiq.experiments import shared_controls as ctl
from trajmiq.quantization import fit_rd_rq16_on_train
from trajmiq.core.eval import encode_trips, _make_quiet_pq
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.training import prepare_or_load_dataset_cache,load_gt_distance_matrix
from trajmiq.experiments.equal_budget import true_neighbors

TRAIN,START,N=6000,7000,10000

def quantize(x,gates):
    # Uniform product quantization from the direct validation protocol.
    pq=_make_quiet_pq(faiss,128,16,8); pq.train(x[:TRAIN]); c=pq.sa_encode(x)
    assert c.shape==(N,16) and c.nbytes==16*N
    book=faiss.vector_to_array(pq.pq.centroids).reshape(16,256,8)
    plain=book[np.arange(16)[None,:],c].reshape(N,128)
    # Give the original allocator only training vectors. Apply each frozen stage
    # to all rows, checking training assignments against the fitted output.
    mu,scale,_,alloc,stages,check=fit_rd_rq16_on_train(x[:TRAIN],gates)
    y=(x-mu)*scale;z=np.zeros_like(y);ids=[]
    for b,levels in enumerate(stages):
        sl=slice(8*b,8*b+8);r=y[:,sl].copy()
        for original,book in levels:
            idx=faiss.IndexFlatL2(8);idx.add(book)
            # Direct (not BLAS) squared distances, as used by PQ assignment.
            prev=faiss.cvar.distance_compute_blas_threshold
            try:
                faiss.cvar.distance_compute_blas_threshold=N+1
                code=idx.search(r,1)[1][:,0].astype('uint8')
            finally:faiss.cvar.distance_compute_blas_threshold=prev
            if not np.array_equal(original,code[:TRAIN]):
                # Use the PQ encoder itself for exact tie decisions on these vectors.
                q=_make_quiet_pq(faiss,8,1,8);faiss.copy_array_to_vector(book.ravel(),q.pq.centroids);q.is_trained=True
                code=q.sa_encode(r)[:,0];assert np.array_equal(original,code[:TRAIN])
            ids.append(code);z[:,sl]+=book[code];r-=book[code]
    assert np.array_equal(z[:TRAIN],check) and np.column_stack(ids).nbytes==16*N and sum(alloc)==16
    return alloc,dict(fp32=x,uniform=plain,residual=(z/scale)+mu)


def counts(x,w,db,truth):
    # Same score arithmetic in both arms. Constant omitted blocks make no ranking contribution.
    query=np.ascontiguousarray(x[START:]*w,dtype=np.float64)
    gallery=np.ascontiguousarray(db*w,dtype=np.float64)
    norms=np.sum(gallery**2,axis=1);hits=[]
    for lo in range(0,len(query),128):
        scores=norms[None,:]-2*(query[lo:lo+128]@gallery.T)
        scores[np.arange(len(scores)),START+lo+np.arange(len(scores))]=np.inf
        order=np.argsort(scores,axis=1,kind='stable')[:,:250]
        assert not (order==(START+lo+np.arange(len(scores)))[:,None]).any()
        match=(order[:,:,None]==truth[lo:lo+len(scores),None,:]).any(axis=2)
        hits.append(np.column_stack([match[:,:d].sum(axis=1) for d in (10,50,250)]))
    return np.concatenate(hits)


def run(ds,seed,arm,s1,fit,output,device):
    if output.exists():raise FileExistsError(output)
    start=time.monotonic(); torch.set_num_threads(1);torch.set_num_interop_threads(1);faiss.omp_set_num_threads(1)
    if device=='cuda' and (not torch.cuda.is_available() or torch.cuda.get_device_properties(0).major>=8):
        raise ValueError('For FP32 encoding use a pre-Ampere CUDA device, or run on CPU.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=torch.load(s1,map_location='cpu',weights_only=False);saved=torch.load(fit/'fp32.pt',map_location='cpu',weights_only=True)
    assert saved['arm']==arm and saved['seed']==seed==ck['seed'] and saved['dataset']==ds and saved['epochs']==36
    assert saved['stage1_sha256']==hashlib.sha256(s1.read_bytes()).hexdigest() and saved['selection']=='fp32'
    assert (saved['train_end'],saved['val_end'])==(TRAIN,START)
    original=json.loads((fit/'summary.json').read_text())['test']['fp32'];assert saved['epoch']==original['validation']['epoch'] and saved['kind']==original['validation']['kind']
    corpus,norm,store,_=prepare_or_load_dataset_cache(ds,Path('data'),TRAIN)
    assert norm.preproc_hash==saved['preproc_hash'] and len(corpus)==N
    model=ctl.setup(ck,norm,arm);model.load_state_dict(saved['model_state_dict'],strict=True);model.eval()
    with torch.no_grad():
        x,_=encode_trips(model.to(device),store,torch.device(device),batch_size=96,return_unweighted_psi=True)
    model.cpu()
    assert x.shape==(N,128) and np.isfinite(x).all();x=np.ascontiguousarray(x,dtype=np.float32)
    print('Encoded',ds,seed,arm,time.monotonic()-start,flush=True)
    gates={m:model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRIC_NAMES}
    alloc,db=quantize(x,gates);print('Allocation',alloc,flush=True)
    stats={k:[] for k in db};
    for m in METRIC_NAMES:
        truth=true_neighbors(load_gt_distance_matrix(ds,m,Path('data')),START,N)
        for k,y in db.items():stats[k].append(counts(x,gates[m],y,truth))
    rates={k:(np.asarray(v).mean(axis=(0,1))*10).tolist() for k,v in stats.items()}
    result={'dataset':ds,'seed':seed,'arm':arm,'epoch':saved['epoch'],'kind':saved['kind'],'epochs':36,'stage1':saved['stage1_sha256'],'preprocessing':norm.preproc_hash,'selected':'fp32','metrics':list(METRIC_NAMES),'depths':[10,50,250],'allocation':alloc,'scores':rates,'hits':{k:np.asarray(v).tolist() for k,v in stats.items()},'prior':original['macro']}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,separators=(',',':'),allow_nan=False)
    print('DONE',ds,seed,arm,rates,time.monotonic()-start,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',required=True,choices=['geolife','tdrive','porto'])
    ap.add_argument('--seed',type=int,default=2021)
    ap.add_argument('--arm',required=True,choices=['structured','dense','grouped','trajmiq_lite','fresh_full'])
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    s1=Path('model/checkpoints')/f'trajmiq_v3p2_{args.dataset}_s{args.seed}_s1'/'stage1_best.pt'
    fit=Path('results/layouts')/f'{args.dataset}_s{args.seed}'/args.arm
    run(args.dataset,args.seed,args.arm,s1,fit,args.out,args.device)
