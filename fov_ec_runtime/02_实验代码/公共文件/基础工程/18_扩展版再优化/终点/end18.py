"""Conservative correction of the published exit score on paid, confirmed interruptions only."""
from conv18 import KinematicConv,inputs,DIR,DATA
import torch
import numpy as np
from scipy.special import expit
def fuse(p,m,sub,cut):
    # ALH must exceed 3.5. A failed estimated ALH can only lower a score.
    v=np.where(sub[:,1]<0,np.minimum(p,m),p)
    # Blend the local estimate within the side of q10 supported by the decision above.
    local=np.where(v>=cut,np.maximum(m,cut),np.minimum(m,cut))
    out=.25*v+.75*local
    assert np.array_equal(out>=cut,v>=cut)
    return out
class End18:
    def __init__(self,fold):
        with np.load(DATA/'parameters_b.npz') as f:self.cut=float(f['cut'][fold])
        with np.load(DIR/f'conv_193_{fold}.npz') as f:
            assert f['fold']==fold and fold not in f['train'] and len(f['train'])==4
            self.net=KinematicConv()
            self.net.load_state_dict({k:torch.from_numpy(f[k]) for k in self.net.state_dict()})
            self.net.eval()
    @torch.inference_mode()
    def local(self,received,seen):
        n=np.asarray(seen,dtype='i4')
        assert len(n)==len(received) and np.all((n>=31)&(n<91))
        prob=np.empty(len(n));sub=np.empty((len(n),2))
        for j in np.array_split(np.arange(len(n)),1+len(n)//192):
            if not len(j):continue
            x,b=inputs(received[j],n[j])
            q,_,_,terms=self.net(torch.from_numpy(x).float(),torch.from_numpy(b),torch.from_numpy(n[j]))
            prob[j]=expit(q.numpy().astype(float));sub[j]=terms.numpy()
        return prob,sub
    def predict(self,received,seen,score17):
        m,terms=self.local(received,seen)
        return fuse(np.asarray(score17),m,terms,self.cut)
def build():
    with np.load(DATA/'scores_c.npz') as f:p=f['prob'];row=f['row']
    with np.load(DATA/'x.npz') as f:
        np.testing.assert_array_equal(row,f['row'])
        n=f['n'];a=f['animal'];cut=f['cut']
    eligible=(n<91)
    with np.load(DIR/'conv_193.npz') as f:
        np.testing.assert_array_equal(row,f['row'])
        m=expit(f['logit']);sub=f['sub']
    out=np.full(len(p),np.nan)
    out[eligible]=fuse(p[eligible],m[eligible],sub[eligible],cut[eligible])
    assert np.array_equal(np.isfinite(out),eligible)
    np.savez_compressed(DIR/'scores.npz',row=row,prob=out,local=m,sub=sub)
if __name__=='__main__':build()