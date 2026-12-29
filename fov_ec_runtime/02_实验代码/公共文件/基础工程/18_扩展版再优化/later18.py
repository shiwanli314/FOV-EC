"""Conditional scores at *paid* position 106. Only a confirmed exit may read a shorter endpoint."""
from common18 import *
from locked17 import *
from features17 import encode,history,field31,cal16
from endpoint16 import feature_batch
from geometry import xyz
from pixel import pixel
from end17c import fuse
import torch
from micro import make_input
@torch.inference_mode()
def extended_local(m,x,n):
    assert len(n)==len(x) and np.all((n>=91)&(n<=106)) and x.shape[1]>=max(n)
    pred=np.zeros(len(n))
    for ids in np.array_split(np.arange(len(n)),1+len(n)//256):
        t=n[ids];row,col=np.where(np.arange(106)[None,:]<t[:,None])
        xy=np.zeros((len(t),119,2),'f')
        xy[row,col]=x[ids[row],col]
        assert np.isfinite(xy).all()
        features,base=make_input(xy,t)
        a=torch.from_numpy(features.astype('f2')).float()
        b=torch.from_numpy(base);w=torch.from_numpy(t.astype('i4'))
        for net in m.nets:pred[ids]+=net(a,b,w)[2].sigmoid().numpy()
    return pred/len(m.nets)
class Later:
    def __init__(self,i,old=None):
        self.i=i
        if old is None:
            self.net=Future17(i);self.cond=ConditionalEnd(i);self.end=End16(i);self.local=End17(i)
        else:
            self.net=old.voluntary17;self.cond=old.conditional;self.end=old.calibrator;self.local=old.end17
    def predict_later(self,x,peer):
        n=np.full(len(x),106)
        assert x.shape[1]==106 and np.isfinite(x).all()
        cov=feature_batch(x,n)
        q,k,ext,rad,px=cov
        mix=self.cond.score(cov,n,1,np.full(len(x),13,int))
        natural=self.cond.score(cov,n,14)
        # Hypothetical endpoints, 106 to 119, not the true length.
        fut=self.net.infer(*encode(q,k,px,history(x,peer),n,self.net.cal))
        motion=extended_local(self.local,x,n)
        direct=self.end.infer(cov,n)
        return np.column_stack([mix,natural,fut[:,0],fut[:,4],motion,direct])
    def predict_lost(self,x,n):
        assert ((n>=91)&(n<106)).all()
        cov=feature_batch(x,n)
        a=self.cond.score(cov,n,1);b=self.end.infer(cov,n)
        return fuse(a,b,extended_local(self.local,x,n),self.local.cut)
def coordinates(r):
    xy=np.full((len(r),106,2),np.nan)
    with np.load(P17/'终点'/'seq.npz') as f:
        np.testing.assert_array_equal(f['n'],r.length.clip(upper=119))
        xy[:]=f['xy'][:,:106]
    xy[np.arange(106)[None,:]>=r.length.values[:,None]]=np.nan
    with np.load(HOME.parent/'13_主模型优化'/'缓存'/'prefixes.npz') as f:
        np.testing.assert_array_equal(xy[:,:91],f['xy'])
    return xy
def build():
    from locked15 import roster
    r=roster();xy=coordinates(r)
    post=np.full((len(r),6),np.nan);exitp=np.full(len(r),np.nan)
    n=np.isfinite(xy[:,:,0]).sum(1)
    peer=np.empty((len(r),29))
    for ix in r.groupby(['ID1','ID2']).indices.values():peer[ix]=field31(xy[ix,:31])
    for i,animal in enumerate(BOARS):
        m=Later(i)
        ids=np.flatnonzero((n==106)&(r.ID1==animal))
        for ii in np.array_split(ids,1+len(ids)//384):post[ii]=m.predict_later(xy[ii],peer[ii])
        ids=np.flatnonzero((n>=91)&(n<106)&(r.ID1==animal))
        exitp[ids]=m.predict_lost(xy[ids],n[ids])
        print(animal,flush=True)
    assert np.array_equal(np.isfinite(post).all(1),n==106)
    np.savez(CACHE18/'last.npz',row=r.row.values,post=post,exit=exitp,n=n)
if __name__=='__main__':build()