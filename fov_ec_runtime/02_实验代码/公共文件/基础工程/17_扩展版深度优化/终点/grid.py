"""Terminal correction from active, already received integer coordinates. No future or label inputs."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr,expit,logit
DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[1]
BOARS=('balder','berthrand','emperador','heimdall','loki')
def local(x):
    assert np.isfinite(x).all()
    n,w=x.shape[:2]
    z=x[:,:,0].astype(float)+1j*x[:,:,1]
    d=np.diff(z,axis=1)
    u=(z[:,12:]-z[:,2:-10])/10.
    h=d[:,11:].real*(1.+1j)+u
    R=abs(np.cumsum(u[:,1:],axis=1))
    m=lambda y:y.mean(1)
    base=[76.8*m(abs(d)),2.56*m(abs(h)),76.8*m(abs(u)),76.8*R.max(1)/(w-12)]
    # Geometric bias from binning the integer central step vector and its immediate neighbors.
    F=base+[np.ones(n)/(w-12),np.full(n,w),np.full(n,1./(w-1)),np.full(n,np.sqrt(w))]
    for t in [d,d.real,d.imag,h,u,d[:,11:].real]:
        p=abs(t);v=t[:,1:];q=t[:,:-1]
        F.extend([p.std(1),m(p**2),m(abs(v+q)),m(abs(v-q)),m((v*q.conj()).real),m((v*q.conj()).real<0),
                  m(p==0),m(p<.6),m(p<1.3),m(p<1.8),m(p>2.5),m(p>3),m(p>4),
                  m(np.sqrt(p)),m(np.exp(-p)),m(abs(2*t[:,1:-1]-t[:,:-2]-t[:,2:])),
                  m(abs(t[:,2:]+t[:,1:-1]+t[:,:-2])),m(abs(t[:,1:-1]-.25*(t[:,2:]+t[:,:-2]))),
                  abs(m(t)),abs(m(t[:,:4])),abs(m(t[:,-4:])),m(p[:,:5]),m(p[:,-5:]),p[:,0],p[:,-1],p[:,0]/(w-1)])
    for t in [d,d.real,d[:,11:].real,d.imag,h]:
        v=t[:,1:-1];l=t[:,:-2];r=t[:,2:]
        trend=l+r
        s=abs(v)
        inward=(v*trend.conj()).real/np.maximum(s,1.e-6)
        sample=abs(v-.5*trend)
        direction=(l*r.conj()).real
        bins=[s<.65,(s>=.65)&(s<1.3),(s>=1.3)&(s<1.85),(s>=1.85)&(s<2.5),s>=2.5]
        out=np.stack([np.ones_like(s),np.exp(-sample),np.exp(-abs(l)),np.exp(-abs(r)),np.tanh(inward),
                np.tanh(abs(trend)),np.tanh(abs(l-r)),np.tanh(direction),np.minimum(inward,0),inward,
                np.sqrt(sample),np.exp(-abs(v+l))+np.exp(-abs(v+r)), (sample>.5)&(sample<1.5)],axis=1)
        for b in bins:F.extend(np.einsum('nij,nj->in',out,b)/v.shape[1])
    # Effective magnitude after quantization at x and y, including influence of local smoothed motion.
    for d0,ref in [(d[:,11:],u),(d[:,11:].real*(1.+1j),u),(h,u)]:
        for scale in [.10,.25,.50,.75,1.]:
            F.extend([m(abs(d0+scale*ref)),m(abs(d0-scale*ref))])
        for b in [abs(d0)<.7,abs(d0)<1.2,abs(d0)<1.65]:
            F.extend([m(b*abs(ref)),m(b*abs(d0+ref)),m(b*abs(d0-ref))])
    for t in [d.real,d.imag,d,d[:,11:].real]:
        for lag in [2,3,4,5,7,10]:
            a,b=t[:,lag:],t[:,:-lag]
            F.extend([m(abs(a+b)),m(abs(a-b)),m((a*b.conj()).real),m(abs(a*b))])
    # Start-of-trajectory bias in the missing initial, unexported step.
    for t in [d, d.real, d.imag]:
        for lag in [2,4,8,12]:
            a=t[:,:lag]
            F.extend([m(abs(a))/(w-1),abs(m(a))/(w-1)])
    for lag in [2,3,5,8,12]:
        a=z[:,lag:]-z[:,:-lag]
        F.extend([m(abs(a))/lag,m(abs(a)<.5),m(abs(a)<1.5),m(abs(a)<3.)])
    peak=R.max(1);j=R.argmax(1)
    F.extend([(j==0),(j==w-14),j/(w-12),peak,peak-R[:,-1],
        m(peak[:,None]-R<.25),m(peak[:,None]-R<.5),m(peak[:,None]-R<1.),m(peak[:,None]-R<2.)])
    return np.column_stack(F).astype('f')
def gather(xy,n):
    ids=[];obs=[]
    for w in np.unique(n):
        rows=np.flatnonzero(n==w)
        for ii in np.array_split(rows,1+len(rows)//512):
            ids.append(ii);obs.append(local(xy[ii,:int(w)]))
    return np.concatenate(obs)[np.argsort(np.concatenate(ids))]
def source():
    import pandas as pd
    if not (DIR/'x.npz').exists():
        r=pd.read_csv(ROOT/'00_论文正式版/结果/逐轨判读.csv.gz')
        df=pd.read_csv(ROOT/'03_实验结果/明细/linkage/linkage.csv')
        idx=r.row.values-1;at=(df.n.cumsum()-df.n).values[idx]
        y=df.iloc[idx][['VCL','ALH','VAP','VSL']].values
        assert np.array_equal(df.n.values[idx],r.length)
        raw=pd.read_csv(ROOT/'02_原始数据/Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
        n=np.minimum(r.length.values,119)
        x=raw[at[:,None]+np.minimum(np.arange(119)[None,:],n[:,None]-1)]
        del raw
        v=gather(x,n)
        np.savez(DIR/'x.npz',row=r.row.values,x=v,y=y,n=n,animal=r.ID1.map({a:i for i,a in enumerate(BOARS)}).values,
            valid=r.valid.values&(r.length.values<=119),cut=r.cut.values,eligible=r.valid.values,lost=r.lost.values,truth=r.y.values)
    with np.load(DIR/'x.npz') as f:return dict(f)
def fit(x,y,lam=250):
    mu=x.mean(axis=0,dtype=float);sd=x.std(axis=0,dtype=float).clip(1.e-4)
    z=(x-mu)/sd
    z=np.column_stack([np.ones(len(x)),np.clip(z,-8,8)])
    ridge=lam*np.eye(z.shape[1]);ridge[0,0]=1.e-4
    return dict(weight=np.linalg.solve(z.T@z+ridge,z.T@(y-x[:,:4])),mu=mu,sd=sd)
def correct(x,m):
    z=np.clip((x-m['mu'])/m['sd'],-8,8)
    return x[:,:4]+z@m['weight'][1:]+m['weight'][0]
def gap(k,n):
    v,a,p,s=k.T
    scale=np.sqrt(n/50.)
    D=v-np.maximum.reduce([np.full_like(v,97.),p/.71,s/.32])
    return np.column_stack([D/4.2,(a-3.5)/.19])*scale[:,None]
def infer(x,n,m):
    q=correct(x,m)
    a,b=gap(q,n).T
    return .55*ndtr(a)*ndtr(b)+.45*ndtr(np.minimum(a,b))
def cache():
    src=source();X=src['x'];Y=src['y'];n=src['n']
    print(X.shape,flush=True)
    rows=[]
    for lam in [20.,100.,300.,1000.,3000.]:
        pred=np.zeros_like(Y)
        for i in range(5):
            train=(src['animal']!=i)&src['valid'];test=src['animal']==i
            m=fit(X[train],Y[train],lam)
            pred[test]=correct(X[test],m)
            np.savez_compressed(DIR/f'ridge_{i}_{int(lam)}.npz',fold=i,**m)
        rows.append(pred)
        ix=src['lost']&src['valid']
        print(lam,np.std((Y-pred)[ix],axis=0),flush=True)
    np.savez_compressed(DIR/'grid.npz',row=src['row'],prob=np.array(rows))
if __name__=='__main__':cache()