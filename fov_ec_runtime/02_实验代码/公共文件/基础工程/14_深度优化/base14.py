"""Deep optimization. Read the existing data and models without writing to the earlier studies."""
from pathlib import Path
import sys,os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
HOME=Path(__file__).resolve().parent
OLD=HOME.parent/'13_主模型优化'
sys.path.insert(0,str(OLD))
from output import *
from geometry import xyz,design
from time import perf_counter
C14=HOME/'缓存';M14=HOME/'权重';R14=HOME/'结果'
for folder in [C14,M14,R14]:folder.mkdir(exist_ok=True)
def save(t,name):t.to_csv(R14/name,index=False,encoding='utf-8-sig',float_format='%.14g')
def snap(pack,d,j):
    r,z,scale,forecast,duration=pack
    obs=extract(r,z,d,j,forecast);st=obs['st']
    a=duration[np.searchsorted(W,st),np.arange(len(st))]
    x=terminal(obs,scale,a)
    return obs,a,x
def study(r):
    df=pd.read_csv(DETAIL/'linkage'/'linkage.csv').iloc[r.row.to_numpy()-1]
    assert np.array_equal(r.ID2,df.ID2) and np.array_equal(df.n,r.length)
    return df.reset_index(drop=True)
def targets(r):
    y=study(r)[['VCL','ALH','VAP','VSL']].to_numpy()
    v,a,p,s=y.T
    np.testing.assert_array_equal((v>97)&(a>3.5)&(.32*v>s)&(.71*v>p),r.y)
    return np.column_stack([v-97,a-3.5,.32*v-s,.71*v-p,r.y])
def compact(ev,st,x):
    row={}
    for k in ['main','valid','short']:
        v=ev.evaluate(x,st,k)
        row.update({k+'_'+t:v[t] for t in ['AP','F1','FP','FN','Brier','MAE']})
    return row
