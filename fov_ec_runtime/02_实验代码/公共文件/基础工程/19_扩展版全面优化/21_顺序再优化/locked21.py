"""Preregistered within-project comparison. The fitted v20 and v19 weights are unchanged."""
from base21 import *
from frozen20 import Project19,BOARS,ONLINE,POLICY20,LIMIT19,cache_life,with_score
from scipy.special import expit
from contextlib import contextmanager
import hashlib
sys.path[:0]=[str(HERE/'调度'),str(HERE/'中断')]
from sched21 import bind21
from exit21 import cache21
import frozen20
POLICY='guard21'
RAND=tuple(range(72000,72192))
STRESS=tuple(range(73000,73064))
def lp(s):
    x=s.clip(1.e-9,1-1.e-9)
    return np.log(x)-np.log1p(-x)
def revise(s,w,r,m,e,l):
    z=lp(s)
    down=np.clip(lp(r[:,-1])-z,-1.,0.)*(w<61)
    near=np.minimum.reduce([r[:,1],m[:,2],e[:,2]])
    up=np.clip(lp(near)-z,0.,1.)*(l[:,0]>.15)
    return np.where(down==0,s,expit(z+.30*down)),np.where((down==0)&(up==0),s,expit(z+.60*down+up))
def arms(b,o,life,exit_p,policy):
    first=b.predict(o,LIMIT19)
    if policy==ONLINE:return {'v19':first}
    s=with_score(first,o,life)
    ii=np.flatnonzero(~(o['lost']|o['extend']))
    w=o['st'][ii]
    weak,strong=revise(s[ii],w,o['risk19'][ii],o['neural'][ii],o['extra'][ii],life[0][(w-31)//15,ii])
    h=o['lost']&(o['seen']>=61)&(o['seen']<91)
    assert np.isfinite(exit_p[h]).all()
    def end(x):
        y=x.copy();y[h]=exit_p[h];return y
    a=s.copy();a[ii]=weak
    if policy==POLICY20:return dict(v20=s,early_only=a,exit_only=end(s))
    b2=s.copy();b2[ii]=strong
    return dict(schedule_only=s,without_exit=a,v21=end(a),sensitivity=end(b2))
def fingerprint(create=False):
    frozen20.fingerprint()
    files=[HERE/k for k in ['复核前设定.md','base21.py','locked21.py','调度/sched21.py','调度/stream21.py','中断/exit21.py','validate21.py']]
    out=OUTPUT/'冻结指纹.csv'
    df=pd.DataFrame([dict(file=str(p.relative_to(HERE)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
    if create and not out.exists():save21(df,out.name)
    pd.testing.assert_frame_equal(df,pd.read_csv(out))
