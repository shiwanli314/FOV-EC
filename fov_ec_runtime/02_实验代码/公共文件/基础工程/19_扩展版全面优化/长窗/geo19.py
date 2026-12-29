"""106-point evidence, with a candidate horizon of 0..13. No endpoint data supplied at deployment."""
import os,sys,time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[1]
OLD=ROOT/'17_扩展版深度优化'/'终点'
SRC=ROOT/'18_扩展版再优化'
sys.path.insert(0,str(OLD))
from micro import Local,make_input
class Prior:
    def __init__(self,i):
        with np.load(OLD/f'micro_242_{i}.npz') as f:
            self.net=Local()
            assert f['fold']==i
            self.net.load_state_dict({k:torch.from_numpy(f[k]) for k in self.net.state_dict()})
            self.net.eval()
    @torch.inference_mode()
    def infer(self,x,w):
        rows=[]
        for ii in np.array_split(np.arange(len(w)),1+len(w)//256):
            obs=np.zeros((len(ii),119,2),'f')
            ai,bi=np.where(np.arange(w[ii].max())[None,:]<w[ii,None])
            obs[ai,bi]=x[ii[ai],bi]
            a,b=make_input(obs,w[ii])
            z=torch.from_numpy(a.astype('f2')).float()
            u,v,p=self.net(z,torch.from_numpy(b),torch.from_numpy(w[ii].astype('i4')))
            rows.append(torch.column_stack([u,v,p.sigmoid()]).numpy())
        return np.vstack(rows)
def geometry(x):
    N,w=x.shape[:2]
    assert np.isfinite(x).all()
    z=x[:,:,0].astype(float)+1j*x[:,:,1];d=np.diff(z,axis=1);speed=abs(d)
    u=(z[:,12:]-z[:,2:-10])/10
    h=abs(d[:,11:].real*(1+1j)+u)
    path=np.cumsum(u[:,1:],axis=1)
    peak=abs(path).max(1);end=abs(path[:,-1])
    axis=path[:,-1]/np.maximum(1.e-7,end);direction=axis.conj()
    mean=lambda y:y.mean(1)
    feat=[mean(speed)*76.8,mean(h)*2.56,mean(abs(u))*76.8,peak,end,peak-end,
          abs(path).argmax(1)/(w-12),np.log(1+np.minimum.reduce([z[:,-1].real,z[:,-1].imag,639.-z[:,-1].real,479.-z[:,-1].imag]).clip(0))]
    for value in (speed,abs(d.real),h,abs(u)):
        avg=mean(value);sd=value.std(1)
        feat.extend([avg,sd,mean(abs(np.diff(value,axis=1))),mean(value==0),mean(value[:,:5])-avg])
        for lag in [3,7,13,21]:
            feat.extend([mean(value[:,-lag:])-avg,value[:,-lag:].std(1)])
    for j in [3,7,11,18]:
        v=mean(u[:,-j:])*direction;dv=mean(d[:,-j:])*direction
        feat.extend([v.real,abs(v.imag),abs(v),dv.real,abs(dv.imag),peak-abs(path[:,-j])])
    grid=np.arange(1,14)[None,:]
    model=[]
    # Continue the observed average motion by a line or a recent turn; retain projected maxima.
    for j in [5,11]:
        v=mean(u[:,-j:])*direction
        turn=np.angle(mean(u[:,j:]*u[:,:-j].conj()))/j
        for phase in [0.,1.]:
            vel=v[:,None]*np.exp(1j*turn[:,None]*phase*((j-1)/2+grid))
            R=abs(end[:,None]+vel.cumsum(1))
            model.append(np.maximum.accumulate(np.maximum(peak[:,None],R),1)-peak[:,None])
    # Continue raw positions and reapply the exact trailing 10-position window. Known old coordinates
    # contribute to the first ten future smoothed velocities.
    for j in [4,9,14]:
        sp=mean(d[:,-j:]);pred=z[:,-1,None]+grid*sp[:,None]
        lag=np.c_[z[:,-10:],pred[:,:3]]
        R=abs(path[:,-1,None]+np.cumsum((pred-lag)/10.,axis=1))
        model.append(np.maximum.accumulate(np.maximum(peak[:,None],R),1)-peak[:,None])
    curve=np.stack(model,axis=2)
    features=np.column_stack(feat+[curve[:,6,:],curve[:,-1,:],np.zeros(N)+w/106])
    return features.astype('f'),np.pad(curve,((0,0),(1,0),(0,0))).astype('f')
def make():
    t=time.time()
    with np.load(OLD/'seq.npz') as f:x=f['xy'];n=f['n']
    with np.load(OLD/'x.npz') as f:
        np.testing.assert_array_equal(n,f['n']);row=f['row'];valid=f['valid'];animal=f['animal']
    # Real donor labels at 13 and 6 remaining positions. Fixed 106 cohort preserves the actual
    # mixture of natural endpoints. No true future information enters the 106 test feature branch.
    ids=[];width=[];group=[]
    for j,take in enumerate((13,6,-1)):
        mask=(n>=106) if take==-1 else ((n>=61+take)&(n<119)&valid)
        ii=np.flatnonzero(mask)
        ids.extend(ii);width.extend(n[ii]-take if take!=-1 else np.full(len(ii),106));group.extend(np.full(len(ii),j))
    ix=np.array(ids);w=np.array(width);g=np.array(group)
    out=[];a=[];b=[]
    for k in np.unique(w):
        for ii in np.array_split(np.flatnonzero(w==k),1+int((w==k).sum())//384):
            p,q=geometry(x[ix[ii],:k]);out.append(ii);a.append(p);b.append(q)
    back=np.argsort(np.concatenate(out))
    np.savez(DIR/'geom.npz',a=np.vstack(a)[back],b=np.vstack(b)[back],ix=ix,w=w,grp=g,row=row)
    print('N',len(ix),round(time.time()-t,1),flush=True)
    for i in range(5):
        m=Prior(i)
        selected=(animal[ix]!=i)|(g==2)
        pred=np.full((len(ix),9),np.nan,'f')
        rows=np.flatnonzero(selected)
        pred[rows]=m.infer(x[ix[rows]],w[rows])
        np.save(DIR/f'local_{i}.npy',pred)
        print(i,round(time.time()-t,1),flush=True)
if __name__=='__main__':make()