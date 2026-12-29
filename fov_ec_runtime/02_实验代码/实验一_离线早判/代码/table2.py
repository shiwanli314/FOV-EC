"""Combine the original offline controls and the matched/free TEASER replays."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'公共文件'))
from 项目路径 import P
OUT=P/'结果'/'外部对照'
BOARS=('balder','berthrand','emperador','heimdall','loki')
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,f1_score

TARGET=P/'结果/T2_离线早判.csv'
ORDER=[
    ('fixed61','Fixed 61'),('Simple31','Simple31'),
    ('Symmetric exact','CALIMERA (symmetric, matched)'),('q10 exact','CALIMERA (q10, matched)'),
    ('Teaser exact','TEASER (matched)'),('PathFlat','PathFlat'),
    ('Symmetric free','CALIMERA (symmetric, free)'),('q10 free','CALIMERA (q10, free)'),
    ('Teaser free','TEASER (free)'),('fixed91','Fixed 91 (reference)')]

def summarize():
    original=pd.read_csv(P/'结果/源表/T2_offline.csv')
    add=pd.read_csv(OUT/'teaser_summary.csv')
    folds=pd.read_csv(OUT/'teaser_folds.csv')
    scored=pd.read_csv(OUT/'teaser_tracks.csv.gz',float_precision='round_trip')
    for key in ['Teaser exact','Teaser free']:
        a=scored.loc[scored.Policy==key]
        s=add[add.Policy==key].iloc[0]
        assert len(a)==6054 and a.row.is_unique and a.y.sum()==898
        np.testing.assert_array_equal(a.prediction,a.score>=a.cut)
        assert a.stop.isin([31,46,61,76,91]).all()
        maxima=a.groupby(['boar','video']).stop.max()
        assert len(maxima)==270
        vals=[]
        for g in BOARS:
            t=a[a.boar==g]
            q=folds[(folds.Policy==key)&(folds.boar==g)].iloc[0]
            assert len(t)==q.N and t.cut.nunique()==1
            if key=='Teaser exact':assert t.stop.sum()==61*len(t)
            else:assert not t.forced_stop.any() and not t.forced_extensions.any()
            vals.append([average_precision_score(t.y,t.score),f1_score(t.y,t.prediction)])
        fp=(a.prediction&~a.y).sum();fn=(~a.prediction&a.y).sum()
        np.testing.assert_allclose([a.stop.mean(),maxima.mean(),*np.mean(vals,axis=0),fp,fn],
            [s.Track,s.Field,s.AP,s.F1,s.FP,s.FN],rtol=0,atol=1e-12)
    all_rows=pd.concat([original,add]).set_index('Policy')
    assert all_rows.index.is_unique
    rows=[dict(Method=name,Source=key,**all_rows.loc[key].to_dict()) for key,name in ORDER]
    out=pd.DataFrame(rows)
    out[['FP','FN']]=out[['FP','FN']].astype(int)
    assert len(out)==10 and out.Method.is_unique and out.Source.is_unique
    assert set(out.Source)==set(all_rows.index)
    assert set(out.loc[out.Track==61,'Source'])=={'fixed61','Simple31','Symmetric exact','q10 exact','Teaser exact','PathFlat'}
    return out

def build():
    df=summarize()
    df.to_csv(TARGET,index=False,encoding='utf-8-sig',float_format='%.15g')
    print('Table 2:',len(df),'policies in one table')
def check():
    pd.testing.assert_frame_equal(summarize(),pd.read_csv(TARGET),rtol=0,atol=1.e-10,check_dtype=False)
    print('Verified Table 2: 2 TEASER replays and 8 original rows.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    if sys.argv[1:]==['--check']:check()
    elif len(sys.argv)==1:build()
    else:raise ValueError('Only --check is supported')
