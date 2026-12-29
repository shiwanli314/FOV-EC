"""Represent one completed prefix. All 15 candidate extensions use visible coordinates only."""
from pathlib import Path
import os,sys
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
HERE14=Path(__file__).resolve().parent
P13=HERE14.parents[1]/'13_主模型优化'
sys.path.insert(0,str(P13))
import numpy as np
from geometry import xyz,calibrate
SW=(31,46,61,76)
def motion(x):
    assert np.isfinite(x).all()
    n,w=x.shape[:2]
    z=x[:,:,0].astype(float)+1j*x[:,:,1]
    s=np.pad(np.cumsum(z,axis=1),((0,0),(1,0)))
    path=(s[:,10:]-s[:,:-10])/10
    first=path[:,3];pos=path[:,-1]
    r=pos-first;peak=abs(path[:,3:]-first[:,None]).max(1)
    m=np.arange(1,15)
    u=path[:,1:]-path[:,:-1]
    raw=np.diff(z,axis=1)
    # Approximate endpoint after a constant-velocity extrapolation. Through lag ten the
    # other end of each moving average still includes actual observed coordinates.
    def min_d(p):return np.minimum.reduce([p.real,p.imag,639-p.real,479-p.imag])
    rad=[];extra=[]
    at=z[:,-4:].mean(1)
    for k in [4,9,15]:
        vel=(z[:,-5:].mean(1)-z[:,-5-k:-k].mean(1))/k
        zz=at[:,None]+vel[:,None]*(m[None,:]+1.5)
        join=np.column_stack([z[:,-9:],zz])
        t=np.pad(np.cumsum(join,axis=1),((0,0),(1,0)))
        p=(t[:,10:]-t[:,:-10])/10.
        rad.append(np.maximum.accumulate(np.column_stack([peak,abs(p-first[:,None])]),axis=1)-peak[:,None])
        extra.extend([np.tanh(min_d(zz[:,j])/5.) for j in [0,6,13]])
    for k in [3,7]:
        vel=u[:,-k:].mean(1)
        p=r[:,None]+vel[:,None]*m
        rad.append(np.maximum.accumulate(np.column_stack([peak,abs(p)]),axis=1)-peak[:,None])
    extra.extend([np.log1p(min_d(at)),np.log1p(min_d(z[:,-1])),np.log1p(min_d(z[:,0]))])
    unit=r/(abs(r)+.001)
    for a in [z[:,-1]-at,z[:,-1]-pos,at-pos]:
        b=a*unit.conj();extra.extend([b.real,abs(b.imag),abs(a)])
    for lag in [1,2,4,7,10]:
        b=u[:,-lag]*unit.conj();extra.extend([b.real,abs(b.imag),abs(b)])
    for lag in [1,2,3,4,5,6]:
        t=raw[:,-lag];extra.extend([abs(t),abs(t.real)])
    extra.append(np.argmax(abs(path[:,3:]-first[:,None]),axis=1)==w-13)
    return np.column_stack(extra).astype('f'),np.stack(rad,axis=2).astype('f')
def design(q,k,w,ext,rad,cal):
    v,a,p=(q[:,:3]+np.clip((q-cal['mu'])/cal['sd'],-6,6)@cal['weight'][1:]+cal['weight'][0]).T
    peak=k[:,0]
    d=w-12.
    t=np.arange(15)
    ceiling=.32*v/76.8
    g=np.sqrt(31./w)
    growth=(ceiling[:,None]*(d[:,None]+t)-peak[:,None])
    crossings=(growth[:,:,None]-rad)
    m=rad.mean(2)
    phys=np.column_stack([v,a,p,v-a*24,peak*76.8/d,g,w/76,
            v-97,a-3.5,.71*v-p,growth[:,0],growth[:,7],growth[:,-1],
            (v-97)/g,(a-3.5)/g,(.71*v-p)/g,
            np.tanh(growth[:,0]),np.tanh(growth[:,7]),np.tanh(growth[:,-1]),
            (np.tanh(crossings)).mean(axis=1),m[:,-1],m[:,7],m[:,-1]-m[:,7]])
    x=np.column_stack([phys,k,q[:,3:],ext])
    return x.astype('f'),np.column_stack([v,a,p,peak,d,g]).astype('f')
def features(x):
    q,k=xyz(x)
    ext,rad=motion(x)
    return q,k,ext,rad
def cache_training():
    import pandas as pd
    r=pd.read_csv(P13.parent/'03_实验结果'/'明细'/'Delayed'/'predictions.csv.gz')
    t=pd.read_csv(P13.parent/'03_实验结果'/'明细'/'linkage'/'linkage.csv')
    index=r.row.values-1
    start=(t.n.cumsum().values-t.n.values)[index]
    c=pd.read_csv(P13.parent/'02_原始数据'/'Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
    a=np.load(P13/'缓存'/'geometry.npz')
    row=a['idx'];w=a['w'];dt=r.length.values[row]-w
    use=np.isin(w,SW)|((dt>=0)&(dt<15)&(w<=104))
    idx=row[use];w=w[use]
    assert np.array_equal(a['source'],r.row)
    q=a['q'][use];k=a['k'][use]
    extra=[];proj=[]
    for width in np.unique(w):
        sel=np.flatnonzero(w==width)
        for ii in np.array_split(sel,1+len(sel)//1024):
            x=c[start[idx[ii],None]+np.arange(width)]
            ext,rad=motion(x)
            extra.append(ext);proj.append(rad)
    end=a['ends']
    np.savez(HERE14/'training.npz',idx=idx,w=w,q=q,k=k,ext=np.vstack(extra),rad=np.vstack(proj),
             eq=a['q'][end],ei=row[end],truth=a['target'],row=r.row.values)
if __name__=='__main__':cache_training()