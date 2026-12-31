"""Compare identical linear bounds evaluated in two orders with packed search on Appendix R IDs."""
from pathlib import Path
import os,sys,json,time,argparse
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import math
import numba as nb
from trajmiq.experiments.matched_exact import linear_top10
from trajmiq.core.exact_bnb import PackedSTRTreeIndex,metric2d_ieee,_hausdorff_ea,_dtw_ea,_frechet_ea,_erp_ea
from trajmiq.core.preprocess import IsotropicNormalizer,load_raw_dataset
ULP=U=1.0-1e-11

@nb.njit(fastmath=False, inline='always')
def rect(px, py, x0, y0, x1, y1):
    dx = 0.0
    if px < x0: dx = x0 - px
    elif px > x1: dx = px - x1
    dy = 0.0
    if py < y0: dy = y0 - py
    elif py > y1: dy = py - y1
    return math.sqrt(dx * dx + dy * dy)


@nb.njit(fastmath=False)
def max_exceeds(p, r, cut):
    x0, y0, x1, y1 = r[0], r[1], r[2], r[3]
    for i in range(p.shape[0]):
        if rect(p[i, 0], p[i, 1], x0, y0, x1, y1) * ULP > cut: return True
    return False


@nb.njit(fastmath=False)
def sum_exceeds(p, r, cut):
    x0, y0, x1, y1 = r[0], r[1], r[2], r[3]; t = 0.0
    for i in range(p.shape[0]):
        t += rect(p[i, 0], p[i, 1], x0, y0, x1, y1)
        if t * ULP > cut: return True
    return False


@nb.njit(fastmath=False)
def erp_exceeds(p, r, gx, gy, cut):
    x0, y0, x1, y1 = r[0], r[1], r[2], r[3]; t = 0.0
    for i in range(p.shape[0]):
        d = rect(p[i, 0], p[i, 1], x0, y0, x1, y1)
        if d > 0.0:
            dx = p[i, 0] - gx; dy = p[i, 1] - gy; g = math.sqrt(dx * dx + dy * dy)
            t += d if d < g else g
            if t * ULP > cut: return True
    return False



@nb.njit(fastmath=False)
def tight(q,qid,xy,off,n,mbr,ep,mass,pivots,piv,mid,gx,gy,K):
    x0,y0,x1,y1=q[:,0].min(),q[:,1].min(),q[:,0].max(),q[:,1].max(); qb=np.array([x0,y0,x1,y1]); qm=0.0; L=len(q)
    if mid==3:
        for i in range(L):
            dx=q[i,0]-gx; dy=q[i,1]-gy; qm+=math.sqrt(dx*dx+dy*dy)
    P=len(pivots); qp=np.empty(P)
    for p in range(P): qp[p]=metric2d_ieee(q,xy[off[pivots[p]]:off[pivots[p]+1]],mid,gx,gy)
    D=np.full(K,np.inf); I=np.full(K,-1,dtype=np.int64); tau=np.inf; cut=np.inf; calls=0
    ax,ay,bx,by=q[0,0],q[0,1],q[L-1,0],q[L-1,1]
    for j in range(n):
        if mid==0:
            if max(max(abs(x0-mbr[j,0]),abs(y0-mbr[j,1])),max(abs(x1-mbr[j,2]),abs(y1-mbr[j,3])))*U>cut: continue
        elif mid==3:
            m=mass[j]
            if (abs(qm-m)-1e-12*max(qm,m))*U>cut: continue
            far=False
            for p in range(P):
                v=piv[j,p]
                if (abs(qp[p]-v)-1e-12*max(qp[p],v))*U>cut: far=True; break
            if far: continue
        else:
            sx=ax-ep[j,0]; sy=ay-ep[j,1]; ex=bx-ep[j,2]; ey=by-ep[j,3]; s=math.sqrt(sx*sx+sy*sy); e=math.sqrt(ex*ex+ey*ey)
            if mid==1 and L>=2 and off[j+1]-off[j]>=2:
                if (s+e)*U>cut: continue
            elif max(s,e)*U>cut: continue
        if j==qid: continue
        b=xy[off[j]:off[j+1]]
        if tau<np.inf:
            r=mbr[j]
            if mid==0:
                if max_exceeds(q,r,cut): continue
            elif mid==1:
                if sum_exceeds(q,r,cut) or sum_exceeds(b,qb,cut): continue
            elif mid==2:
                if max_exceeds(q,r,cut) or max_exceeds(b,qb,cut): continue
            elif erp_exceeds(q,r,gx,gy,cut) or erp_exceeds(b,qb,gx,gy,cut): continue
        calls+=1
        d=_hausdorff_ea(q,b,tau) if mid==0 else _dtw_ea(q,b,tau) if mid==1 else _frechet_ea(q,b,tau) if mid==2 else _erp_ea(q,b,gx,gy,tau)
        if d<tau:
            p=K-1
            while p>0 and d<D[p-1]: D[p]=D[p-1]; I[p]=I[p-1]; p-=1
            D[p]=d; I[p]=j; tau=D[K-1]; cut=tau+(1e-12*tau+1e-15) if tau<np.inf else np.inf
    return I,D,calls+P


from trajmiq.core.exact_bnb import _node_lower_bound,_heap_push,_heap_pop

@nb.njit(fastmath=False,inline='always')
def iv(v,lo,hi): return lo-v if v<lo else (v-hi if v>hi else 0.0)


@nb.njit(fastmath=False)
def node_far(c,mid,q,qb,qm,qp,L,nmbr,nx,ns,ne,nm,nl,plo,phi,cut):
    """Constant-time members of _node_lower_bound."""
    if mid==3:
        m=iv(qm,nm[c,0],nm[c,1])-1e-12*max(qm,nm[c,1])
        if m*U>cut: return True
        for p in range(len(qp)):
            v=iv(qp[p],plo[c,p],phi[c,p])-1e-12*max(qp[p],phi[c,p])
            if v*U>cut: return True
        return False
    e=max(max(iv(qb[0],nmbr[c,0],nx[c,0]),iv(qb[1],nmbr[c,1],nx[c,1])),max(iv(qb[2],nx[c,2],nmbr[c,2]),iv(qb[3],nx[c,3],nmbr[c,3])))
    if e*U>cut: return True
    if mid==0: return False
    s=rect(q[0,0],q[0,1],ns[c,0],ns[c,1],ns[c,2],ns[c,3]); t=rect(q[L-1,0],q[L-1,1],ne[c,0],ne[c,1],ne[c,2],ne[c,3])
    if mid==1 and L>=2 and nl[c]>=2: return (s+t)*U>cut
    return max(s,t)*U>cut


@nb.njit(fastmath=False)
def search(q,K,qid,mid,gx,gy,xy,off,leaf_ids,is_leaf,clo,chi,nmbr,nx,ns,ne,nm,nl,pivots,plo,phi,Lm,Le,Lw,Lp,Lo,Ln):
    L=q.shape[0]; qb=np.array([q[0,0],q[0,1],q[0,0],q[0,1]]); qm=0.0
    for i in range(L):
        x,y=q[i,0],q[i,1]
        if x<qb[0]: qb[0]=x
        if x>qb[2]: qb[2]=x
        if y<qb[1]: qb[1]=y
        if y>qb[3]: qb[3]=y
        if mid==3: dx=x-gx; dy=y-gy; qm+=math.sqrt(dx*dx+dy*dy)
    P=len(pivots); qp=np.empty(P); calls=0
    for p in range(P): qp[p]=_erp_ea(q,xy[off[pivots[p]]:off[pivots[p]+1]],gx,gy,1e308); calls+=1
    D=np.full(K,1e308); I=np.full(K,-1,dtype=np.int64); tau=1e308; tol=1e308
    hk=np.empty(len(is_leaf)+16); hv=np.empty(len(is_leaf)+16,dtype=np.int64); hs=_heap_push(hk,hv,0,0.0,0)
    x0,y0,x1,y1=qb[0],qb[1],qb[2],qb[3]; ax,ay,bx,by=q[0,0],q[0,1],q[L-1,0],q[L-1,1]
    while hs>0:
        lb,u,hs=_heap_pop(hk,hv,hs)
        if lb>tol: break
        if is_leaf[u]==1:
            for z in range(clo[u],chi[u]):
                if mid==0:
                    if max(max(abs(x0-Lm[z,0]),abs(y0-Lm[z,1])),max(abs(x1-Lm[z,2]),abs(y1-Lm[z,3])))*U>tol: continue
                elif mid==3:
                    w=Lw[z]
                    if (abs(qm-w)-1e-12*max(qm,w))*U>tol: continue
                    far=False
                    for p in range(P):
                        v=Lp[z,p]
                        if (abs(qp[p]-v)-1e-12*max(qp[p],v))*U>tol: far=True; break
                    if far: continue
                else:
                    sx=ax-Le[z,0]; sy=ay-Le[z,1]; ex=bx-Le[z,2]; ey=by-Le[z,3]; s=math.sqrt(sx*sx+sy*sy); e=math.sqrt(ex*ex+ey*ey)
                    if mid==1 and L>=2 and Ln[z]>=2:
                        if (s+e)*U>tol: continue
                    elif max(s,e)*U>tol: continue
                j=leaf_ids[z]
                if j==qid: continue
                b=xy[Lo[z]:Lo[z]+Ln[z]]; r=Lm[z]
                if mid==0:
                    if max_exceeds(q,r,tol): continue
                    d=_hausdorff_ea(q,b,tol)
                elif mid==1:
                    if sum_exceeds(q,r,tol) or sum_exceeds(b,qb,tol): continue
                    d=_dtw_ea(q,b,tol)
                elif mid==2:
                    if max_exceeds(q,r,tol) or max_exceeds(b,qb,tol): continue
                    d=_frechet_ea(q,b,tol)
                else:
                    if erp_exceeds(q,r,gx,gy,tol) or erp_exceeds(b,qb,gx,gy,tol): continue
                    d=_erp_ea(q,b,gx,gy,tol)
                calls+=1
                if d<D[K-1] or (d==D[K-1] and (I[K-1]<0 or j<I[K-1])):
                    p=K-1
                    while p>0 and (d<D[p-1] or (d==D[p-1] and j<I[p-1])): D[p]=D[p-1]; I[p]=I[p-1]; p-=1
                    D[p]=d; I[p]=j; tau=D[K-1]; tol=tau*(1.0+1e-12)+1e-15 if tau<1e150 else 1e308
        else:
            for c in range(clo[u],chi[u]):
                if node_far(c,mid,q,qb,qm,qp,L,nmbr,nx,ns,ne,nm,nl,plo,phi,tol): continue
                b_c=_node_lower_bound(c,mid,gx,gy,q,qb,qm,qp,nmbr,nx,ns,ne,nm,nl,plo,phi)
                if b_c<=tol: hs=_heap_push(hk,hv,hs,b_c,c)
    return I,calls


class FastTree:
    def __init__(self,t):
        o=t.leaf_traj_ids; c=np.ascontiguousarray
        self.t=t; self.a=(c(t.mbr[o]),c(t.endpts[o]),c(t.erp_mass[o]),c(t.db_pivot_dists[o]) if t.metric_id==3 else np.zeros((0,0)),c(t.offsets[o]),c(t.offsets[o+1]-t.offsets[o]))
    def query(self,q,K,qid):
        t=self.t
        return search(q,K,qid,t.metric_id,t.gx,t.gy,t.flat_xy,t.offsets,t.leaf_traj_ids,t.node_is_leaf,t.node_child_lo,t.node_child_hi,t.node_mbr,t.node_ext,t.node_start_mbr,t.node_end_mbr,t.node_mass_bounds,t.node_min_len,t.pivot_ids,t.node_piv_lo,t.node_piv_hi,*self.a)


def measure(tree, q, label):
    xy,off=tree.flat_xy,tree.offsets
    t=time.perf_counter_ns(); pts=xy[off[q]:off[q+1]]
    if label=='fast_tree':
        ids,calls=tree.accelerated.query(pts,10,q)
    elif label=='tree':
        ids,calls=tree.query_single(pts,k_top=10,exclude_id=q)
    else:
        fields=(pts,q,xy,off,tree.n_db,tree.mbr,tree.endpts,tree.erp_mass,tree.pivot_ids,tree.db_pivot_dists,tree.metric_id,tree.gx,tree.gy)
        ids,_,calls=linear_top10(*fields) if label=='full' else tight(*fields,10)
    elapsed=time.perf_counter_ns()-t
    return ids.tolist(),int(calls),elapsed


def run():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);out=ap.parse_args().out
    if out.exists(): raise FileExistsError(out)
    rng=np.random.default_rng(2021);results=[]
    for ds,n,tr,first,fp in [('geolife',10000,6000,9900,'7e8a7b0e0d771310'),('porto_1m',1000000,50000,999800,'e2175191e91dfdf2')]:
        dataset=load_raw_dataset(Path('data'),ds);norm=IsotropicNormalizer.fit_on_train(dataset,(0,tr));xy,off=dataset.slice_xy_packed();gx,gy=norm.erp_gap
        assert norm.preproc_hash==fp and len(dataset)==n
        for m in ('hausdorff','dtw','frechet','erp'):
            order=['full','first','tree','fast_tree'];temp=PackedSTRTreeIndex(xy,off,64,m,gx,gy,train_end=64,fanout=16)
            temp.accelerated=FastTree(temp)
            for k in order:measure(temp,1,k)
            tree=PackedSTRTreeIndex(xy,off,n,m,gx,gy,train_end=tr,fanout=16)
            tree.accelerated=FastTree(tree)
            rows=[]
            for q in range(first,first+100):
                rng.shuffle(order);z={k:measure(tree,q,k) for k in order}
                assert z['full'][:2]==z['first'][:2] and z['full'][0]==z['tree'][0] and z['tree'][:2]==z['fast_tree'][:2]
                rows.append([q,z['tree'][0],z['tree'][1],z['full'][1],z['full'][2],z['first'][2],z['tree'][2],z['fast_tree'][2]])
            print(ds,m,np.array([r[-4:] for r in rows]).mean(0)/1e6,flush=True)
            results.append(dict(ds=ds,metric=m,fp=fp,rows=rows));del tree
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(results,f,allow_nan=False)

if __name__=='__main__':run()
