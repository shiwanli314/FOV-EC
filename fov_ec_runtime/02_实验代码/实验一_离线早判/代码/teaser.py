"""TEASER stopping-rule adaptation for Table 2, using the frozen LatentTree scores.

Schäfer & Leser (2020), doi:10.1007/s10618-020-00690-z, sections 4 and 5.
The reference binary probability-gap feature follows aeon's TEASER. We replace
its base classifier, prediction grid and validation split for this study.
The optional exact-budget projection is specific to this study.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for env in ('OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, f1_score
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'公共文件'))
from 项目路径 import ROOT, P

SOURCE=ROOT/'01_实验代码/cache/offline.zip'
SHA='2b1509251c63541ea94ce0ccc7d243855f1ab7bb7884cc6c64b5e4bff3285a16'
DEST=P/'结果/外部对照'
W=np.array([31,46,61,76,91])
STEP,BUDGET=15,61
GAMMAS=(100.,10.,9.,8.,7.,6.,5.,4.,3.,2.,1.5,1.)
POLICIES=('Teaser exact','Teaser free')


def read_cache():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA
    with ZipFile(SOURCE) as z:
        def load(path):
            obj=np.load(BytesIO(z.read('Boar_LOBO_Study/'+path)),allow_pickle=False)
            if isinstance(obj,np.ndarray):
                return obj
            with obj:
                return dict(obj)
        data=load('common.npz')
        fixed=load('v4/tables/all/predictions.npz')
        a=np.stack([load(f'v4/latent/L4Mix_{t}.npy')[:5] for t in W])
        b=np.stack([load(f'v3/core/NaturalHGB_{t}.npy')[:5] for t in W])
        params=[load(f'v4/predictor/LatentTree_{i}.npz') for i in range(5)]
    n=len(data['row'])
    assert n==6054 and data['y'].sum()==898 and len(np.unique(data['row']))==n
    assert a.shape==b.shape==(5,5,n) and len(data['animals'])==5
    assert len(set(zip(data['g'],data['video'])))==270
    for i,p in enumerate(params):
        assert list(p['terms'])==['L4Mix','NaturalHGB']
        held=data['g']==i
        for j,t in enumerate(W):
            c=p[f'head{t}']
            u=expit(c[0]*a[j,i,held]+c[1]*b[j,i,held]+c[2])
            np.testing.assert_allclose(u,fixed[f'LatentTree_fixed{t}'][0,held],atol=1e-10,rtol=0)
    return data,a,b,params


def gate_features(prob,cut):
    # Translate the q10 decision boundary to 0.5 for the binary gate only.
    q=expit(logit(prob)-logit(cut))
    return np.column_stack((1-q,q,np.abs(2*q-1)))


def fit_gate(x,gamma):
    return OneClassSVM(kernel='rbf',nu=.05,gamma=gamma,tol=1e-4,cache_size=64).fit(x)


def choose_gates(prob,labels,groups,cut,animal,stored):
    """Only the four outer-training animals are allowed into this routine."""
    ids=np.unique(groups)
    assert len(ids)==4 and prob.shape==(5,len(labels))
    models=[]
    validation=np.zeros_like(prob[:-1],dtype=bool)
    records=[]
    for j,t in enumerate(W[:-1]):
        x=gate_features(prob[j],cut)
        correct=(prob[j]>=cut)==labels
        if stored is None:
            rows=[]
            for gamma in GAMMAS:
                hit=[]
                for h in ids:
                    fitted=fit_gate(x[correct&(groups!=h)],gamma)
                    hit.append(np.mean(fitted.predict(x[correct&(groups==h)])==1))
                rows.append(dict(boar=animal,window=t,gamma=gamma,
                                 **{f'cv{k+1}':v for k,v in enumerate(hit)},acceptance=np.mean(hit)))
        else:
            rows=stored.loc[(stored.boar==animal)&(stored.window==t)].to_dict('records')
            assert tuple(r['gamma'] for r in rows)==GAMMAS
            for r in rows:
                np.testing.assert_allclose(r['acceptance'],np.mean([r[f'cv{k}'] for k in range(1,5)]),
                                           rtol=0,atol=1e-13)
        # Equal weight over the four boars. Ties use the published grid order.
        best=int(np.argmax([r['acceptance'] for r in rows]))
        chosen=GAMMAS[best]
        for k,r in enumerate(rows):
            if stored is not None:
                assert r['selected']==(k==best)
            r['selected']=k==best
            records.append(r)
        for h in ids:
            fitted=fit_gate(x[correct&(groups!=h)],chosen)
            validation[j,groups==h]=fitted.predict(x[groups==h])==1
        models.append(fit_gate(x[correct],chosen))
    return models,validation,records


def follow(prob,cut,v,*,models=None,safe=None,exact=False):
    """All reads for decisions are at the current checkpoint on active tracks."""
    assert (models is None)!=(safe is None)
    n=prob.shape[1]
    step=np.zeros(n,dtype=int)
    streak=np.zeros(n,dtype=int)
    last=np.full(n,-1,dtype=int)
    override=np.zeros(n,dtype=int)
    forced=np.zeros(n,dtype=bool)
    active=np.arange(n)
    remaining=n*((BUDGET-W[0])//STEP)
    for j in range(len(W)-1):
        if not len(active):
            break
        p=prob[j,active]
        assert np.isfinite(p).all()
        label=p>=cut
        x=gate_features(p,cut)
        admitted=(models[j].predict(x)==1) if models is not None else safe[j,active]
        streak[active]=np.where(admitted,1+streak[active]*(last[active]==label),0)
        last[active]=label
        want=streak[active]<v
        extend=want.copy()
        if exact:
            # Same feasibility interval as CALIMERA exact in the original offline.py.
            slots=len(W)-1-j
            lower=(remaining+slots-1)//slots
            upper=min(remaining,len(active))
            assert 0<=lower<=upper
            k=int(np.clip(want.sum(),lower,upper))
            if k!=want.sum():
                # Preserve all wait requests first. For unavoidable changes within
                # one class, favor continuing smaller gaps, then original row order.
                order=np.lexsort((active,x[:,2],~want))
                extend[:]=False
                extend[order[:k]]=True
                override[active]+=extend&~want
                forced[active]|=want&~extend
            remaining-=k
            assert extend.sum()==k and remaining>=0
        active=active[extend]
        step[active]=j+1
    if exact:
        assert remaining==0 and W[step].sum()==BUDGET*n
    return step,override,forced


def select_count(prob,labels,cut,safe,animal):
    rows=[]
    for v in range(1,6):
        stop=follow(prob,cut,v,safe=safe)[0]
        yhat=prob[stop,np.arange(len(labels))]>=cut
        acc=np.mean(labels==yhat)
        mean=W[stop].mean()
        early=1-mean/W[-1]
        hm=2*acc*early/(acc+early)
        rows.append(dict(boar=animal,v=v,accuracy=acc,mean_positions=mean,earliness_gain=early,HM=hm))
    count=1+int(np.argmax([r['HM'] for r in rows]))
    for r in rows:r['selected']=r['v']==count
    return count,rows


def evaluate(check_only):
    cache=read_cache()
    data,a,b,params=cache
    y,g,animals,video,row=[data[k] for k in ('y','g','animals','video','row')]
    saved=pd.read_csv(DEST/'teaser_gates.csv',float_precision='round_trip') if check_only else None
    records=[]; settings=[]; details=[]; tracks=[]
    for i,animal in enumerate(animals):
        test=g==i
        train=~test
        weights=np.stack([params[i][f'head{t}'] for t in W])
        z=weights[:,0,None]*a[:,i]+weights[:,1,None]*b[:,i]+weights[:,2,None]
        prob=expit(z)
        assert np.isfinite(prob).all()
        cut=float(params[i]['cut'].item())
        np.testing.assert_allclose(np.quantile(prob[2,train&(y==1)],.1),cut,atol=1e-9,rtol=0)
        models,safe,grid=choose_gates(prob[:,train],y[train],g[train],cut,animal,saved)
        v,tuning=select_count(prob[:,train],y[train],cut,safe,animal)
        records.extend(grid);settings.extend(tuning)
        for label in POLICIES:
            exact=label==POLICIES[0]
            p=prob[:,test]
            s,extra,forced=follow(p,cut,v,models=models,exact=exact)
            masked=np.where(np.arange(len(W))[:,None]>s[None,:],np.nan,p)
            audit=follow(masked,cut,v,models=models,exact=exact)
            for got,expected in zip(audit,(s,extra,forced)):
                np.testing.assert_array_equal(got,expected)
            scores=masked[s,np.arange(len(s))]
            choice=scores>=cut
            truth=y[test].astype(bool)
            per_video=pd.Series(W[s]).groupby(video[test]).max()
            if not exact:assert not extra.any() and not forced.any()
            details.append(dict(Policy=label,boar=animal,N=len(s),positive=int(truth.sum()),cut=cut,v=v,
                                Track=W[s].mean(),Field=per_video.mean(),videos=len(per_video),
                                used=int(W[s].sum()),field_sum=int(per_video.sum()),
                                AP=average_precision_score(truth,scores),F1=f1_score(truth,choice),
                                FP=int((choice&~truth).sum()),FN=int((~choice&truth).sum()),
                                forced_stop=int(forced.sum()),forced_extensions=int(extra.sum()),
                                tracks_with_forced_extension=int((extra>0).sum())))
            tracks.append(pd.DataFrame(dict(Policy=label,row=row[test],boar=animal,video=video[test],
                                            y=truth,score=scores,cut=cut,prediction=choice,stop=W[s],
                                            forced_stop=forced,forced_extensions=extra)))
        print(animal,'v',v,'selected gamma',[m.gamma for m in models],flush=True)
    folds=pd.DataFrame(details)
    scores=pd.concat(tracks,ignore_index=True)
    assert not scores.duplicated(['Policy','row']).any() and len(scores)==12108
    aggregate=[]
    for key in POLICIES:
        f=folds[folds.Policy==key]
        assert len(f)==5 and f.N.sum()==6054 and f.positive.sum()==898 and f.videos.sum()==270
        if key==POLICIES[0]:assert (f.Track==61).all() and f.used.sum()==369294
        aggregate.append(dict(Policy=key,Track=f.used.sum()/f.N.sum(),Field=f.field_sum.sum()/f.videos.sum(),
                              AP=f.AP.mean(),F1=f.F1.mean(),FP=int(f.FP.sum()),FN=int(f.FN.sum())))
    summary=pd.DataFrame(aggregate)
    result={'teaser_gates.csv':pd.DataFrame(records),'teaser_streaks.csv':pd.DataFrame(settings),
            'teaser_folds.csv':folds,'teaser_tracks.csv.gz':scores,'teaser_summary.csv':summary}
    if not check_only:DEST.mkdir(parents=True,exist_ok=True)
    for name,frame in result.items():
        path=DEST/name
        if check_only:
            saved_frame=pd.read_csv(path,float_precision='round_trip')
            pd.testing.assert_frame_equal(frame,saved_frame,atol=1e-12,rtol=0,check_dtype=False)
        else:
            frame.to_csv(path,encoding='utf-8-sig',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Please enable assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Read the saved gamma grid and recompute both replays without writing.')
    with threadpool_limits(limits=1):
        evaluate(parser.parse_args().check)
