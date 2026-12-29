"""Read only the original cohort and the frozen Delayed+Extra system."""
from pathlib import Path
import os,sys
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SRC=ROOT/'01_实验代码'; DETAIL=ROOT/'03_实验结果'/'明细'
CACHE=HERE/'缓存';OUT=HERE/'结果';MODEL=HERE/'权重'
for p in CACHE,OUT,MODEL:p.mkdir(exist_ok=True)
sys.path.insert(0,str(SRC))
from run import data
import numpy as np,pandas as pd
from enhanced.current_replay import _prefixes
from enhanced.delayed import DelayedExtra,verify_delayed_weights,vectors
from enhanced.predictor import W,BOARS
def write(d,name):
    d.to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.13g')
def roster():
    return pd.read_csv(DETAIL/'Delayed'/'predictions.csv.gz',dtype={'ID2':str})
def make():
    verify_delayed_weights()
    xy,r=data(ROOT/'02_原始数据')
    orig=roster()
    for k in r:np.testing.assert_array_equal(r[k],orig[k])
    out=dict(row=r.row.values,xy=xy.astype('f'),feature=np.full((5,len(r),4),np.nan),
        expert=np.full((4,len(r)),np.nan),motion=np.full((5,len(r),27),np.nan,dtype='f'))
    for i,animal in enumerate(BOARS):
        ix=np.flatnonzero(r.ID1==animal)
        model=DelayedExtra(i)
        v,e=_prefixes(model,xy[ix])
        out['feature'][:,ix]=v;out['expert'][:,ix]=e
        for j,w in enumerate(W):
            k=ix[np.isfinite(v[j,:,1])]
            for a in np.array_split(k,3):
                out['motion'][j,a]=np.column_stack(vectors(xy[a,:w]))
        print('prefixes',animal,flush=True)
    np.testing.assert_array_equal(np.isfinite(out['feature'][:,:,1]),np.array(W)[:,None]<=r.length.values)
    np.savez(CACHE/'prefixes.tmp.npz',**out)
    (CACHE/'prefixes.tmp.npz').replace(CACHE/'prefixes.npz')
def load():
    if not (CACHE/'prefixes.npz').is_file():make()
    with np.load(CACHE/'prefixes.npz') as f:z=dict(f)
    assert np.array_equal(z['row'],roster().row)
    return z
if __name__=='__main__':make()
