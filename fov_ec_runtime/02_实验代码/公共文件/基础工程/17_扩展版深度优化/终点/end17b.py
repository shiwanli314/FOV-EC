"""Score only confirmed exits, from the received coordinates up to the last packet."""
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
import torch
from micro import Local,make_input
DIR=Path(__file__).resolve().parent
def _log(x):return logit(np.clip(x,1.e-7,1.-1.e-7))
def fuse(conditional,endpoint,local,cut):
    p=.5*(conditional+endpoint)
    # Low local probabilities are a separate piece of evidence for ambiguous exits.
    weight=.5*np.clip(1.-local/.3,0,1)
    v=p+(local-p)*weight
    z=_log(v);c=_log(cut)
    score=expit(z+.75*np.tanh(abs(z-c))*np.tanh(_log(local)-z))
    assert np.array_equal(v>=cut,score>=cut)
    return score
class End17:
    def __init__(self,fold):
        self.nets=[]
        with np.load(DIR/'parameters_b.npz') as f:
            self.cut=f['cut'][fold]
            seeds=f['seeds']
        for seed in seeds:
            with np.load(DIR/f'micro_{seed}_{fold}.npz') as f:
                assert f['fold']==fold
                net=Local()
                net.load_state_dict({name:torch.from_numpy(f[name]) for name in net.state_dict()})
                self.nets.append(net.eval())
    @torch.inference_mode()
    def local(self,received,seen):
        if not len(seen):return np.empty(0)
        assert len(received)==len(seen) and np.min(seen)>=31 and np.max(seen)<91
        pred=np.zeros(len(seen))
        for idx in np.array_split(np.arange(len(seen)),1+len(seen)//256):
            n=seen[idx]
            xy=np.zeros((len(idx),119,2),dtype='f')
            # Gather only valid, received coordinates. No access to anything beyond the exit.
            r,c=np.where(np.arange(int(n.max()))[None,:]<n[:,None])
            xy[r,c]=received[idx[r],c]
            assert np.isfinite(xy).all()
            feat,base=make_input(xy,n)
            f=torch.from_numpy(feat.astype('f2')).float()
            b=torch.from_numpy(base)
            t=torch.from_numpy(n.astype('i4'))
            for model in self.nets:
                pred[idx]+=model(f,b,t)[2].sigmoid().numpy()
        return pred/len(self.nets)
    def predict(self,received,seen,conditional,endpoint):
        m=self.local(received,np.asarray(seen))
        return fuse(np.asarray(conditional),np.asarray(endpoint),m,self.cut)
def build(seeds):
    from grid import source,ROOT
    d=source();n=d['n']
    cut=np.array([np.unique(d['cut'][d['animal']==k]).item() for k in range(5)])
    np.savez_compressed(DIR/'parameters_b.npz',cut=cut,seeds=seeds)
    with np.load(ROOT/'16_进阶优化/缓存/received.npz') as f:
        np.testing.assert_array_equal(f['row'],d['row'])
        conditional=f['b1']
    with np.load(ROOT/'16_进阶优化/缓存/end.npz') as f:
        np.testing.assert_array_equal(f['row'],d['row'])
        endpoint=f['prob']
    pred=np.full(len(n),np.nan);new=pred.copy()
    with np.load(DIR/'seq.npz') as f:xy=f['xy'][:,:91].astype('f');np.testing.assert_array_equal(n,f['n'])
    expected=np.mean([np.load(DIR/f'micro_{k}.npz')['prob'] for k in seeds],axis=0)
    for k in range(5):
        ix=np.flatnonzero((d['animal']==k)&(n<91))
        m=End17(k)
        obs=xy[ix].copy();obs[np.arange(91)[None,:]>=n[ix,None]]=np.nan
        pred[ix]=m.local(obs,n[ix])
        new[ix]=fuse(conditional[ix],endpoint[ix],pred[ix],m.cut)
        assert np.isfinite(new[ix]).all()
    print('max batch deviation',np.nanmax(abs(pred-expected)),flush=True)
    np.testing.assert_allclose(pred,expected,atol=2.e-5,rtol=0,equal_nan=True)
    np.savez_compressed(DIR/'scores_b.npz',row=d['row'],prob=new,local=pred)
if __name__=='__main__':build([242])