"""Nested grouped evaluation. CLI: python -B benchmark.py METHOD --work PATH."""
import os
for env in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
import argparse, time, itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from cohort import BOARS, METHODS, SEED, OUT, Path, prepare

def estimator(key,jobs):
    if key=='lr':return LogisticRegression(C=1,max_iter=1500,tol=1e-7,random_state=SEED)
    if key=='svm':return SVC(kernel='rbf',C=3.,gamma='scale',cache_size=256,random_state=SEED)
    if key=='et':
        return ExtraTreesClassifier(n_estimators=200,min_samples_leaf=3,max_features='sqrt',random_state=SEED,n_jobs=jobs)
    if key=='xgb':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300,learning_rate=.06,max_depth=6,min_child_weight=3,
                             subsample=.85,colsample_bytree=.85,tree_method='hist',n_jobs=jobs,
                             objective='binary:logistic',eval_metric='logloss',random_state=SEED)
    if key=='cat':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=350,learning_rate=.07,depth=7,l2_leaf_reg=3,
                                  loss_function='Logloss',verbose=False,allow_writing_files=False,
                                  random_seed=SEED,thread_count=jobs)
    raise KeyError(key)

def run(key,work,jobs):
    start=time.perf_counter()
    work.mkdir(exist_ok=True,parents=True)
    if not (work/'all.npz').exists():prepare(work/'all.npz')
    with np.load(work/'all.npz') as src:
        a={k:src[k] for k in src.files if k!='series' or key in ('mini','hydra','mrh','lstm','inception')}
    ix=a['owner']; pig=a['pig']; y=a['y']; row=a['row']
    groups=pig[ix]; labels=y[ix].astype(int)
    weight=1/np.bincount(ix)[ix]
    np.testing.assert_allclose(np.bincount(ix,weights=weight),1,rtol=0,atol=1e-12)
    test=a['test']; cal=a['pilot61']
    assert len(test)==19991 and len(cal)==6054 and np.array_equal(ix[test],np.arange(len(test)))
    assert np.all(a['seen'][cal]==61) and not a['lost'][cal].any()
    target=cal[labels[cal]==1]
    assert len(target)==898
    oof=np.full((5,len(y)),np.nan)
    pred=np.full(len(y),np.nan)
    if key in ('mini','hydra'):
        from temporal_models import setup, predict
        series=setup(key,a['series'],work,jobs)
    if key=='mrh':
        from mr_hydra import setup, predict
        series=setup(key,a['series'],work,jobs)
    if key in ('lstm','inception'):
        from neural import setup, predict
        series=setup(key,a['series'],work,jobs)
    def split_score(held):
        k=len(held)
        train=np.flatnonzero(~np.isin(groups,held))
        eval_idx=(target[np.isin(groups[target],held)] if k==2 else test[pig==held[0]])
        assert set(groups[train]).isdisjoint(held) and set(groups[eval_idx])==set(held)
        w=weight[train].copy()
        w/=w.mean()
        if key in ('mini','hydra','mrh','lstm','inception'):
            scores=predict(key,series,a['X'],train,eval_idx,labels[train],w,jobs)
        else:
            model=estimator(key,jobs)
            x,t=a['X'][train],a['X'][eval_idx]
            if key in ('lr','svm'):
                scale=StandardScaler().fit(x,sample_weight=w)
                x,t=scale.transform(x),scale.transform(t)
            model.fit(x,labels[train],sample_weight=w)
            scores=model.decision_function(t) if key=='svm' else model.predict_proba(t)[:,1]
        return held,train,eval_idx,scores
    logs=[];member_rows=[]
    from concurrent.futures import ThreadPoolExecutor
    for k in (2,1):
        splits=itertools.combinations(range(5),k)
        if key=='svm':
            with ThreadPoolExecutor(max_workers=min(jobs,3)) as pool:
                results=pool.map(split_score,splits)
        else:
            results=map(split_score,splits)
        for held,train,eval_idx,scores in results:
            if key=='inception':
                assert scores.shape==(len(eval_idx),5) and np.isfinite(scores).all()
                detail=pd.DataFrame(scores,columns=['seed_'+str(SEED+j) for j in range(5)])
                detail.insert(0,'row',row[ix[eval_idx]])
                detail.insert(0,'holdout','|'.join(BOARS[i] for i in held))
                member_rows.append(detail)
                scores=scores.mean(1)
            scores=np.asarray(scores,dtype=float).reshape(-1)
            assert len(scores)==len(eval_idx) and np.isfinite(scores).all()
            for i in held:
                if k==2:
                    use=groups[eval_idx]!=i
                    dest=ix[eval_idx[use]]
                    assert np.isnan(oof[i,dest]).all()
                    oof[i,dest]=scores[use]
                else:pred[ix[eval_idx]]=scores
            logs.append(dict(holdout='|'.join(BOARS[i] for i in held),training_boars='|'.join(BOARS[i] for i in range(5) if i not in held),
                             n_train_tracks=len(np.unique(ix[train])),n_prefix=len(train),n_pred=len(eval_idx)))
            print(key,held,'elapsed',round(time.perf_counter()-start,1),flush=True)
    assert np.isfinite(pred).all()
    cut=np.empty(len(y)); records=[]
    for i,name in enumerate(BOARS):
        j=np.flatnonzero(np.isfinite(oof[i]))
        assert set(j)==set(ix[target[pig[ix[target]]!=i]])
        cut[pig==i]=np.quantile(oof[i,j],.1)
        for m in j:
            records.append((name,BOARS[pig[m]],int(row[m]),oof[i,m]))
    OUT.mkdir(parents=True,exist_ok=True)
    if member_rows:
        pd.concat(member_rows,ignore_index=True).to_csv(OUT/'inception_members.csv.gz',index=False)
    pd.DataFrame(records,columns=['outer','inner','row','score61']).to_csv(OUT/(key+'_q10.csv.gz'),index=False)
    pd.DataFrame(dict(row=row,score=pred,cut=cut,positive=pred>=cut)).to_csv(OUT/(key+'.csv.gz'),index=False)
    pd.DataFrame(logs).to_csv(OUT/(key+'_folds.csv'),index=False)
    print(key,'complete',len(pred),'positives',sum(pred>=cut),flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=METHODS)
    p.add_argument('--work',type=Path,required=True,help='Empty scratch folder for this dataset, reusable across methods.')
    p.add_argument('--jobs',type=int,default=4)
    args=p.parse_args()
    run(args.method,args.work.resolve(),args.jobs)
