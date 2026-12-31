"""Rebuild appendices AH–AI from the exported measurements, including workload mixtures.
No model weights, raw coordinates, fitting, or inference required. Requires NumPy.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import gzip
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MEASURES = ('hausdorff','dtw','frechet','erp')
DEPTHS = (250,375,500,625,750,1000)


def require(ok,why):
    if not ok: raise ValueError(why)


def rows(name):
    path=ROOT/'evidence'/name
    with (gzip.open if name.endswith('.gz') else open)(path,'rt',encoding='ascii',newline='') as f:
        yield from csv.DictReader(f,delimiter='\t')


def num(value):
    return str(Decimal(str(round(float(value),9))).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))


def interval(sample):
    return '['+', '.join(num(v) for v in np.quantile(sample,[.025,.975]))+']'


def boot(measurements, replay=False):
    # Use Python's original query draws for Appendix AG; new panels use NumPy.
    import random
    # Entire rows are matched draws: all systems, depths, measures and seeds move together.
    x=np.asarray(measurements,dtype='d'); n=x.shape[0]; rng=np.random.default_rng(2021)
    prior=random.Random(2021)
    means=[]
    for _ in range(100):
        idx=([prior.choices(range(n), k=n) for j in range(100)] if replay else rng.integers(0,n,size=(100,n)))
        counts=np.array([np.bincount(row,minlength=n) for row in idx],dtype='d')
        means.append((counts@x.reshape(n,-1)/n).reshape((100,)+x.shape[1:]))
    return np.concatenate(means)


def put(data,key,values):
    require(key not in data,'Duplicate request')
    data[key]=values


def record(d):
    h=int(d['hits']);t=sum(int(d[s+'_ns']) for s in ('encode','scan','refine'))
    require(0<=h<=10 and t>0,'Invalid measurements')
    return [10*h,t/1e6]


def workload():
    data={}
    for d in rows('requests.tsv.gz'):
        if int(d['screen']) and not int(d['direct']):
            put(data,(int(d['draw']),d['measure'],d['method'],int(d['depth'])),record(d))
    require(len(data)==24000,'RAM panel')
    grid=[];raw=[]
    for arm in ('50K','200K'):
        for c in (250,500):
            for name,depth in ((arm,c),('LM',500)):
                raw.append([[data[i,m,name,depth] for m in MEASURES] for i in range(1000)])
    x=np.moveaxis(np.asarray(raw),0,1).reshape(1000,2,2,2,4,2)
    samples=boot(x,replay=True);means=x.mean(0)
    for p in (0,.25,.5,.75,.90,1):
        w=np.array([(1-p)/3]*3+[p]);a=np.einsum('...ij,i->...j',means,w);b=np.einsum('...ij,i->...j',samples,w)
        for i,arm in enumerate(('50K','200K')):
            da=a[i,:,0,:]-a[i,:,1,:];db=b[:,i,:,0,:]-b[:,i,:,1,:]
            grid.append((int(p*100),arm,num(da[1,0]),interval(db[:,1,0]),num(da[0,0]),interval(db[:,0,0]),num(da[0,1]),interval(db[:,0,1])))
    return grid


def envelope(lm,limit):
    # Compare all pure depths and all feasible two-depth lotteries within ONE landmark index.
    # This is a mean-cost constraint, not a per-request SLA or a timing from fractional depth.
    v=lm[...,0];t=lm[...,1]
    best=np.max(np.where(t<=limit[...,None],v,-np.inf),axis=-1)
    for i,j in combinations(range(len(DEPTHS)),2):
        den=t[...,j]-t[...,i]
        prob=(limit-t[...,i])/np.where(den==0,1,den)
        valid=(den!=0)&(prob>=0)&(prob<=1)
        best=np.maximum(best,np.where(valid,v[...,i]+prob*(v[...,j]-v[...,i]),-np.inf))
    require(np.isfinite(best).all(),'No feasible comparator for this budget')
    return best


def budget():
    data={}
    for d in rows('erp_budget.tsv.gz'):
        require(int(d['scored'])>=int(d['depth']),'Underfilled screen')
        put(data,(int(d['draw']),d['method'],int(d['depth'])),record(d))
    require(len(data)==16000,'ERP sweep size')
    cases=[(m,c) for m in ('LM','wide') for c in DEPTHS]+[(m,c) for m in ('50K','200K') for c in (250,500)]
    x=np.array([[data[i,m,c] for m,c in cases] for i in range(1000)])
    means=x.mean(0);samples=boot(x);arms=[];contrasts=[]
    for i,(name,c) in enumerate(cases):
        arms.append((name,c,num(means[i,0]),num(means[i,1]),num(np.quantile(x[:,i,1],.95))))
        if name not in ('50K','200K'):continue
        for j,lm in ((0,'LM'),(6,'wide')):
            match=envelope(means[j:j+6],means[i,1]);delta=means[i,0]-match
            paired=samples[:,i,0]-envelope(samples[:,j:j+6],samples[:,i,1])
            ref=j+5 if c==500 else j+3
            g=means[i]-means[ref];gs=samples[:,i]-samples[:,ref]
            print('Measured',name,c,'minus',lm,cases[ref][1],':',num(g[0]),interval(gs[:,0]),num(g[1]),interval(gs[:,1]))
            contrasts.append((name,c,lm,num(means[i,1]),num(means[i,0]),num(match),num(delta),interval(paired)))
    return arms,contrasts


def layouts():
    matches={};fits={}
    for d in rows('layout_fits.tsv'):
        key=(d['dataset'],int(d['seed']),d['arm']); require(sum(int(d['B'+str(j)]) for j in range(16))==16,'Code size');put(fits,key,(d['epoch'],d['kind']))
    for d in rows('frozen_layouts.tsv.gz'):
        key=(d['dataset'],int(d['seed']),d['arm'],d['codec'])
        x=matches.setdefault(key,np.full((3000,3),-1,dtype=np.int16))
        i=int(d['query']);require(0<=i<3000 and x[i,0]==-1,'Misaligned query')
        vals=[int(d[k]) for k in ('hits10','hits50','hits250')]
        require(0<=vals[0]<=vals[1]<=vals[2]<=40,'Nonmonotonic coverage');x[i]=vals
    require(len(fits)==14 and len(matches)==42 and all((x>=0).all() for x in matches.values()),'Incomplete fitted layouts')
    names={'structured':'TrajMIQ','dense':'Dense','grouped':'Grouped','fresh_full':'Fresh full','lite':'Lite'}
    table=[];pairs=[];contrasts=[]
    for ds,label,seeds,arms in [('geolife','GeoLife',[2021,2022,2023],('structured','dense','grouped')),('geolife','GeoLife',[2021],('fresh_full','lite')),('tdrive','T-Drive',[2021],('structured','dense','grouped'))]:
        for s in seeds:
            for arm in arms:
                k=ds,s,arm;epoch,kind=fits[k];fp,u,r=[matches[k+(mode,)].mean(0)*2.5 for mode in ('fp32','uniform','residual')]
                table.append((label,s,names[arm],epoch,kind.upper(),num(fp[0]),num(u[0]),num(r[0]),num(u[1]),num(r[1]),num(u[2]),num(r[2])))
        def mean(arm,mode):return np.mean([matches[ds,s,arm,mode] for s in seeds],axis=0)*2.5
        for arm in arms:
            print(label,arm,*(num(mean(arm,mode)[:,0].mean()) for mode in ('fp32','uniform','residual')))
        for arm in arms[1:]:
            a=arms[0];u=(mean(a,'uniform')-mean(arm,'uniform'))[:,0];r=mean(a,'residual')-mean(arm,'residual')
            contrasts.append((label,names[a]+' vs. '+names[arm],num(u.mean()),num(r[:,0].mean()),num(r[:,2].mean())))
            pairs.append(r[:,[0,2]])
    bs=boot(np.stack(pairs,axis=1));ct=[]
    for i,(ds,method,u,r,c) in enumerate(contrasts):ct.append((ds,method,u,r,interval(bs[:,i,0]),c,interval(bs[:,i,1])))
    return table,ct


def refits():
    data={};wins=0
    for d in rows('validation_16.tsv'):
        k=d['dataset'],d['setting'];data.setdefault(k,[]).append(float(d['val']))
        if d['setting']=='rms_16' and float(d['test'])>float(d['best_pq_baseline']):wins+=1
    for ds in ('porto','tdrive','geolife'):
        choices={k:sum(v)/4 for (dataset,k),v in data.items() if ds==dataset and len(v)==4}
        require(len(choices)==8 and max(choices,key=choices.get)=='rms_16','Unexpected validation winner')
    require(wins==10,'Shared score count')
    dsname={'geolife':'GeoLife','tdrive':'T-Drive','porto':'Porto'};ms={'hausdorff':'Hausdorff','dtw':'DTW','frechet':r"Fr\'echet",'erp':'ERP'}
    return [(dsname[d['dataset']],ms[d['measure']],*(num(100*float(d[x])) for x in ('original_fp32','refit_fp32','original_pq','refit_pq','refit_opq'))) for d in rows('baseline_refits.tsv') if d['method']=='trajcl']


def bound_order():
    data={}
    for row in rows('bound_order.tsv'):
        key=(row['dataset'],row['measure'],int(row['draw']))
        put(data,key,[int(row[k])/1e6 for k in ('linear_ns','cheap_linear_ns','tree_ns','cheap_tree_ns')])
    require(len(data)==800,'Missing or duplicated exact queries')
    labels=('Hausdorff','DTW',r"Fr\'echet",'ERP')
    output=[]
    for ds,name in [('geolife','GeoLife'),('porto_1m','Porto-1M')]:
        for m,label in zip(MEASURES,labels):
            times=np.asarray([data[ds,m,i] for i in range(100)])
            require((times>0).all(),'Invalid exact times')
            avg=times.mean(axis=0)
            draws=np.random.default_rng(2021).integers(100,size=(10000,100))
            bootmeans=times[draws].mean(axis=1)
            lo,hi=np.quantile(bootmeans[:,1]/bootmeans[:,3],[.025,.975])
            output.append((name,label,*(f'{x:.2f}' for x in avg),f'{avg[1]/avg[3]:.2f}',f'$[{lo:.2f},{hi:.2f}]$'))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--export',type=Path,help='Write regenerated TeX to a new directory instead of comparing to the supplement')
    out=p.parse_args().export
    if out:out.mkdir(parents=True,exist_ok=False)
    arms,contrasts=budget();table,gaps=layouts()
    for label,lines in [('bound_order',bound_order()),('erp_sweep',arms),('erp_equal',contrasts),('erp_mix',workload()),('residual_layouts',table),('residual_gaps',gaps),('trajcl_refit',refits())]:
        tex=''.join(' & '.join(map(str,line))+r' \\'+'\n' for line in lines)
        print(label+'\n'+tex)
        if out:(out/(label+'.tex')).open('x').write(tex)
        else:require(tex==(ROOT/'supplement/src/evidence'/(label+'.tex')).read_text(),'Stale exhibit: '+label)
    print('PASS: 14 frozen fits, 16,000 ERP requests, 24,000 screened RAM requests and baseline controls.')

if __name__=='__main__':main()
