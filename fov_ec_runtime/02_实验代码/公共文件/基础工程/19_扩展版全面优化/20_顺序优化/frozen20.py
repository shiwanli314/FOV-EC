"""Locked v20 candidate with the same q10 classification threshold."""
from paths20 import *
from locked19 import Project19,ONLINE,LIMIT19,BOARS
from scipy.special import expit
import hashlib
sys.path.insert(0,str(P/'调度'))
from sched20 import bind20
POLICY20='gate_demand6'
RAND=tuple(range(62000,62192))
STRESS=tuple(range(63000,63064))
def logp(x):
    v=x.clip(1.e-5,1-1.e-5)
    return np.log(v)-np.log1p(-v)
def adjust(base,risk,near,blind):
    a=near.astype(float);b=blind.astype(float);r=risk.astype(float)
    assert np.isfinite(np.column_stack([base,a,b,r])).all()
    effect=logp((r[:,1:4]*a).sum(1))-logp((r[:,1:4]*b).sum(1))
    mask=(a[:,0]>b[:,0])&(r[:,3]>r[:,1])&(effect<0)
    result=base.copy()
    result[mask]=expit(logp(base[mask])+effect[mask].clip(-1.2,0))
    return result
def cache_life(r):
    outputs=[]
    for i in (1,0):
        with np.load(P/f'life_{i}.npz') as f:
            np.testing.assert_array_equal(f['row'],r.row); outputs.append(f['pred'])
    return outputs
def with_score(base,o,pair):
    ix=np.flatnonzero(~(o['lost']|o['extend']))
    w=(o['st'][ix]-31)//15
    ans=base.copy()
    ans[ix]=adjust(base[ix],o['risk19'][ix],*(x[w,ix] for x in pair))
    return ans
def fingerprint(create=False):
    files=[P/k for k in ['复核前设定.md','paths20.py','frozen20.py','life20.py','links20.py','arc20.py','调度/sched20.py','life_0.npz','life_1.npz','validate20.py']]
    files+=sorted(WEIGHTS.glob('life*.npz'))
    records=[dict(file=str(f.relative_to(P)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
    out=OUT/'冻结指纹.csv'
    if create and not out.exists():save(pd.DataFrame(records),out.name)
    pd.testing.assert_frame_equal(pd.read_csv(out),pd.DataFrame(records))
