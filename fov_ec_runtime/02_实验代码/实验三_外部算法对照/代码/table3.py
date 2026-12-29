"""Build the external-only classifier comparison from held-out track scores."""
from pathlib import Path
import sys,itertools
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,precision_score,recall_score,f1_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cohort import BOARS, METHODS, OUT, P, PROPOSED, WINDOWS, SEED, cohort
TARGET=P/'结果/T3_外部算法对照.csv'
METRICS=['AP','F1','Precision','Recall','FP','FN','MAE']
def check_members(r,p,q):
    """Match every outer and inner prediction to the mean of the five members."""
    m=pd.read_csv(OUT/'inception_members.csv.gz',float_precision='round_trip')
    cols=['seed_'+str(SEED+j) for j in range(5)]
    assert list(m.columns)==['holdout','row']+cols
    assert len(m)==len(p)+len(q) and not m.duplicated(['holdout','row']).any()
    assert np.isfinite(m[cols]).all().all() and ((m[cols]>=0)&(m[cols]<=1)).all().all()
    test=pd.DataFrame(dict(holdout=r.ID1,row=r.row,score=p.score))
    hold=['|'.join(b for b in BOARS if b in (a,c)) for a,c in zip(q.outer,q.inner)]
    cal=pd.DataFrame(dict(holdout=hold,row=q.row,score=q.score61))
    merged=pd.concat([test,cal],ignore_index=True).merge(m,on=['holdout','row'],validate='one_to_one')
    assert len(merged)==len(m) and merged.holdout.nunique()==15
    np.testing.assert_allclose(merged.score,merged[cols].mean(axis=1),rtol=0,atol=2.e-15)

def from_file(key,r):
    p=pd.read_csv(OUT/(key+'.csv.gz'),float_precision='round_trip')
    np.testing.assert_array_equal(p.row,r.row)
    assert len(p)==19991 and np.isfinite(p[['score','cut']]).all().all()
    np.testing.assert_array_equal(p.positive,p.score>=p.cut)
    q=pd.read_csv(OUT/(key+'_q10.csv.gz'),float_precision='round_trip')
    assert len(q)==898*4 and not q.duplicated(['outer','row']).any()
    assert np.isfinite(q.score61).all()
    if key=='inception':check_members(r,p,q)
    f=pd.read_csv(OUT/(key+'_folds.csv'))
    assert len(f)==15 and f.holdout.is_unique
    for n in (1,2):
        for part in itertools.combinations(BOARS,n):
            entry=f[f.holdout=='|'.join(part)].iloc[0]
            train=r[~r.ID1.isin(part)]
            assert set(entry.training_boars.split('|'))==set(BOARS)-set(part)
            assert len(train)==entry.n_train_tracks
            assert sum((train.length>=w).sum() for w in WINDOWS)+(train.length<106).sum()==entry.n_prefix
            assert entry.n_pred==((r.main&r.y&r.ID1.isin(part)).sum() if n==2 else r.ID1.isin(part).sum())
    for name in BOARS:
        cal=q[q.outer==name].sort_values('row')
        ref=r[(r.ID1!=name)&r.main&r.y].sort_values('row')
        np.testing.assert_array_equal(cal.row,ref.row)
        np.testing.assert_array_equal(cal.inner,ref.ID1)
        np.testing.assert_allclose(p.cut[r.ID1==name],np.quantile(cal.score61,.1),rtol=0,atol=1.e-12)
    return p.score.to_numpy(),p.cut.to_numpy()

def metrics(t):
    y=t.y.to_numpy();pos=t.positive.to_numpy()
    assert y.any() and not y.all()
    return dict(AP=average_precision_score(y,t.score),F1=f1_score(y,pos),
                Precision=precision_score(y,pos,zero_division=0),Recall=recall_score(y,pos),
                FP=int((pos&~y).sum()),FN=int((~pos&y).sum()))

def summarize():
    full,b=cohort()
    r=full.loc[full.valid].reset_index(drop=True)
    costs=dict(Field=b.field.mean(),Reserved=b.reserved.sum()/b.n.sum())
    assert r.groupby(['ID1','ID2']).ngroups==271
    info={**METHODS,PROPOSED:'Proposed'}
    rows=[];folds=[]
    for key,name in info.items():
        if key==PROPOSED:
            score,cut=r.sensitivity.to_numpy(),r.cut.to_numpy()
        else:
            score,cut=from_file(key,r)
        data=r.assign(score=score,positive=score>=cut,threshold=cut)
        for panel,group,d in [('A','main',data[data.main]),('B','valid',data)]:
            by=[]
            for boar in BOARS:
                v=d[d.ID1==boar]
                assert v.threshold.nunique()==1
                by.append(dict(Panel=panel,Method=name,Source=key,Boar=boar,N=len(v),Positive=int(v.y.sum()),
                               Cut=v.threshold.iloc[0],**metrics(v)))
            folds+=by
            detail=pd.DataFrame(by)
            result={k:detail[k].mean() for k in METRICS[:4]}
            for k in ['FP','FN']:result[k]=int(detail[k].sum())
            rates=d.groupby(['ID1','ID2'])[['positive','y']].mean()
            result['MAE']=100*(rates.positive-rates.y).abs().mean()
            rows.append(dict(Panel=panel,Cohort=group,Method=name,Source=key,**costs,Scored=d.new_seen.mean(),**result))
    summary=pd.DataFrame(rows).sort_values('Panel',kind='stable').reset_index(drop=True)
    assert len(summary)==22 and summary.groupby('Panel').size().eq(11).all()
    assert 'rf' not in set(summary.Source)
    assert summary.groupby('Panel')[['Field','Reserved','Scored']].nunique().eq(1).all().all()
    # Readout reference values from the saved original-order results.
    for panel,ref in [('A',[.9114388423904286,.8251120006338282,183,107]),('B',[.9291381068130893,.84010742483346,477,199])]:
        z=summary[(summary.Panel==panel)&(summary.Source==PROPOSED)].iloc[0]
        np.testing.assert_allclose([z.AP,z.F1,z.FP,z.FN],ref,rtol=0,atol=1.e-12)
    return summary,pd.DataFrame(folds)

def build():
    table,folds=summarize()
    for d,f in [(table,TARGET),(folds,OUT/'逐猪结果.csv')]:
        d.to_csv(f,encoding='utf-8-sig',index=False,float_format='%.15g')
    print(table[['Panel','Method',*METRICS]].round(5).to_string(index=False))

def check():
    for expected,path in zip(summarize(),[TARGET,OUT/'逐猪结果.csv']):
        pd.testing.assert_frame_equal(expected,pd.read_csv(path),rtol=0,atol=1.e-11)
    print('Verified Table 3: 10 external classifiers + Proposed, 2 paired cohorts, 150 training splits, 110 fold rows.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    if sys.argv[1:]==['--check']:check()
    elif len(sys.argv)==1:build()
    else:raise ValueError('Only --check is supported')
