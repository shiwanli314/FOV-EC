"""Read earlier versions unchanged. All writes are confined to study 15."""
from pathlib import Path
import os,sys
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
H15=Path(__file__).resolve().parent
D15=H15/'结果';C15=H15/'缓存';M15=H15/'权重'
for t in [D15,C15,M15]:t.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(H15.parent/'14_深度优化'))
from chosen import *
from stream14 import Candidate
from scipy.special import expit,logit
from time import perf_counter
import hashlib
from sklearn.metrics import f1_score
def put(df,name):
    df.to_csv(D15/name,index=False,encoding='utf-8-sig',float_format='%.14g')
def snapshot():
    # Preserve upstream code, data, frozen models, results, figures and manuscript verbatim.
    base=H15.parent
    content=[]
    for d in base.iterdir():
        if d==H15 or d.name.startswith(('~$','.')):continue
        for f in sorted(d.rglob('*') if d.is_dir() else [d]):
            if not f.is_file() or '__pycache__' in f.parts:continue
            with f.open('rb') as h:checksum=hashlib.file_digest(h,'sha256').hexdigest()
            content.append(dict(path=str(f.relative_to(base)),bytes=f.stat().st_size,sha256=checksum))
    return pd.DataFrame(content).sort_values('path').reset_index(drop=True)
def preserve():
    before=D15/'原始项目指纹.csv';now=snapshot()
    if not before.is_file():put(now,before.name)
    ref=pd.read_csv(before)
    pd.testing.assert_frame_equal(now,ref)
    print(len(now),'upstream files verified')
def grouped(r):return pd.factorize(pd.MultiIndex.from_frame(r[['ID1','ID2']]))[0]
def load15():
    p=data_pack();r=p[0]
    return p,grouped(r),short_bank(r),Evaluation(r)
def original14(pack,d,j,names,sh):
    obs,aux,old,fused,raw=inputs14(pack,MAIN,d,j,sh)
    p=changes(fused,obs,aux,raw,names)
    return obs,aux,p,raw
def v14_dev():
    a=get(MAIN);b=get(MAIN,'test4')
    return {k:np.concatenate([a[k],b[k]]) if k!='row' else a[k] for k in a}
PILOT=DEV+STRESS
def flag(rep):
    names={-1:'original',-2:'reverse',-11:'size_up',-12:'size_down',-13:'dose_up',-14:'dose_down'}
    return names.get(rep,'dev24' if rep<24 else 'new')
def stats_one(ev,st,p,meta):
    return dict(**meta,**compact(ev,st,p))
if __name__=='__main__':preserve()