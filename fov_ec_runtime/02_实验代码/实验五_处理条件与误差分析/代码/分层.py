"""Check Table S1 by treatment, rule margin and observed prefix length."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '公共文件'))
from 归集 import CURRENT,DATA,RESULT,RUN
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
def assessment(t,k):
    values=[]
    for _,g in t.groupby('ID1'):
        p=g[k].to_numpy();y=g.y.to_numpy();x=p>=g.cut.to_numpy()
        tp=(x&y).sum();fp=(x&~y).sum();fn=(~x&y).sum()
        values.append([average_precision_score(y,p) if y.any() else np.nan,
             2*tp/(tp+fp+int(y.sum())) if tp+fp+int(y.sum())>0 else np.nan,fp,fn])
    m=np.array(values)
    e=(t[k].ge(t.cut).astype(float)-t.y).groupby([t.ID1,t.ID2]).mean().abs().mean()*100
    return dict(n=len(t),positive=t.y.sum(),AP=np.nanmean(m[:,0]),F1=np.nanmean(m[:,1]),
                AP_folds=np.isfinite(m[:,0]).sum(),F1_folds=np.isfinite(m[:,1]).sum(),
                FP=int(m[:,2].sum()),FN=int(m[:,3].sum()),MAE=e)
def compute():
    v=pd.read_csv(CURRENT/'原序逐轨.csv.gz')
    info=pd.read_csv(RUN.parent/'03_实验结果/明细/linkage/linkage.csv').iloc[v.row.values-1]
    np.testing.assert_array_equal(info.n,v.length)
    np.testing.assert_array_equal(info.ID2,v.ID2)
    V,A,L,W=info[['VCL','ALH','LIN','WOB']].to_numpy().T
    near=np.abs(np.minimum.reduce([V/97-1,A/3.5-1,1-L/.32,1-W/.71]))<=.1
    v['near']=near
    dose=[];boundary=[]
    for cohort,t in [('main',v[v.main]),('valid',v[v.valid]),('short',v[v.valid&(v.length<61)])]:
        name,k='Proposed','sensitivity'
        for key,g in t.groupby('ID3'):
            dose.append(dict(cohort=cohort,Method=name,Source=k,dose=key,**assessment(g,k)))
        for key,g in t.groupby('near'):
            fn=int(((g[k]<g.cut)&g.y).sum())
            boundary.append(dict(cohort=cohort,Method=name,Source=k,near=key,n=len(g),positive=g.y.sum(),FN=fn,rate=fn/g.y.sum()))

    return {'S3_处理条件.csv':pd.DataFrame(dose), 'S4_规则边界.csv':pd.DataFrame(boundary)}

S1C = 'S1C_提前结束观察.csv'

def early_stops():
    """Post hoc Table 3 comparison on the same FOV-EC prefixes, using the original fold cutoffs."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '实验三_外部算法对照' / '代码'))
    from cohort import BOARS, METHODS, OUT, PROPOSED, cohort

    original, _ = cohort()
    valid = original.loc[original.valid].set_index('row')
    assert valid.index.is_unique
    # The original length is used only to define this retrospective stratum.
    early = valid.new_seen < valid.length
    selected = valid.loc[early]
    assert (len(selected), int(selected.y.sum())) == (12499, 1454)
    assert set(selected.ID1) == set(BOARS)

    rows = []
    for key, name in {**METHODS, PROPOSED: 'FOV-EC'}.items():
        if key == PROPOSED:
            paired = valid[['sensitivity', 'cut']].rename(columns={'sensitivity': 'score'})
        else:
            raw = pd.read_csv(OUT / (key + '.csv.gz'), float_precision='round_trip')
            scores = raw.set_index('row')
            assert scores.index.is_unique and len(scores) == len(valid)
            paired = scores.loc[valid.index]
            np.testing.assert_array_equal(paired.positive, paired.score >= paired.cut)
        assert paired.index.equals(valid.index)
        assert np.isfinite(paired[['score', 'cut']]).all().all()
        assert paired.cut.groupby(valid.ID1).nunique().eq(1).all()
        # Keep the original per-boar threshold. No refitting or subset calibration.
        panel = selected[['ID1', 'ID2', 'y']].join(paired[['score', 'cut']], validate='one_to_one')
        stats = assessment(panel, 'score')
        assert stats['AP_folds'] == stats['F1_folds'] == len(BOARS)
        rows.append(dict(Method=name, Source=key, **{k: stats[k] for k in ('n','positive','AP','F1','FP','FN')}))
    return pd.DataFrame(rows)

def build(check=True, s1c_only=False):
    frames = {} if s1c_only else compute()
    frames[S1C] = early_stops()
    for name,frame in frames.items():
        if check:
            pd.testing.assert_frame_equal(pd.read_csv(DATA/name),frame,check_dtype=False,rtol=0,atol=1e-10)
            print(f"{name} 核对通过，共 {len(frame)} 行")
            if name == S1C:
                print(frame.to_string(index=False))
            else:
                subset=frame[(frame.Method=="Proposed") & (frame.cohort=="valid")]
                print(subset.drop(columns=['Method','Source','cohort']).to_string(index=False))
        else:
            frame.to_csv(DATA/name,encoding='utf-8-sig',index=False,float_format='%.15g')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description="复算补充表 S1 的处理条件、规则边界及提前结束观察分层")
    parser.add_argument('--s1c',action='store_true',help='仅复算实际提前结束观察的轨迹子集')
    parser.add_argument('--write',action='store_true',help='写入所选源表，默认只读核对')
    args=parser.parse_args()
    build(check=not args.write, s1c_only=args.s1c)
