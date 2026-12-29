"""LOBO short-horizon expert. Only interrupted completed prefixes enter the predictor."""
from pathlib import Path
import sys
_HERE=Path(__file__).resolve().parent
if str(_HERE) not in sys.path:sys.path.insert(0,str(_HERE))
from features14 import SW,features,np
from scipy.special import expit,logit
def _odds(x):
    return logit(np.clip(x,1.e-7,1.-1.e-7))
class Short14:
    def __init__(self,fold):
        from net14 import Model
        with np.load(_HERE/f'net_{fold}.npz',allow_pickle=False) as f:
            assert int(f['fold'])==fold
            self.network=Model(dict(f))
    def predict(self,xy,stop):
        """Probability of a positive trajectory conditional on ending in the next 0..14 points."""
        stop=np.asarray(stop)
        if stop.shape!=(len(xy),) or not np.isin(stop,SW).all():raise ValueError('Require 31/46/61/76-point prefixes')
        out=np.empty(len(stop))
        for w in SW:
            idx=np.flatnonzero(stop==w)
            if not len(idx):continue
            for group in np.array_split(idx,1+len(idx)//768):
                x=xy[group,:w]
                if x.shape!=(len(group),w,2) or not np.isfinite(x).all():raise ValueError('Incomplete prefix')
                q,k,ext,rad=features(x)
                out[group]=self.network.predict(q,k,stop[group],ext,rad)[:,0]
        return out
def combine(original,expert,obs,scale,rank=True):
    """Keep all voluntary predictions unchanged. Values of expert on voluntary rows are ignored."""
    h=np.asarray(obs['lost'],bool)
    out=np.asarray(original,dtype=float).copy()
    if not h.any():return out
    e=obs['e'][h];a=obs['short'][h]
    d=_odds(obs['dual'][h]);cut=np.broadcast_to(obs['cut'],h.shape)[h]
    c=_odds(cut);w=np.broadcast_to(scale,h.shape)[h]
    b=np.asarray(expert)[h]
    if not np.isfinite(b).all() or ((b<0)|(b>1)).any():raise ValueError('Not a probability')
    v=.5*(e+_odds(a))
    # Consensus in the two high-confidence regions, prior retained in the ambiguous middle.
    alpha=np.where((b<.01)|(b>cut),.5,0.)
    u=(1-alpha)*v+alpha*_odds(b)
    def correction(t,r):
        z=.25*d+.75*np.where(t<0,w*t,t)
        return z-.5*(1-r)*np.tanh(abs(z-c))
    z=correction(u,(1-alpha)*a+alpha*b)
    # Bounded correction cannot change the current classification.
    if rank:
        strong=correction(_odds(b),b)
        adjusted=z+.75*np.tanh(abs(z-c))*np.tanh(strong-z)
        assert np.array_equal(adjusted>=c,z>=c)
        z=adjusted
    out[h]=expit(z)
    return out
def export():
    with np.load(_HERE/'network.npz') as m:
        np.savez_compressed(_HERE/'scores.npz',prob=m['prob'][:,:,0],row=m['row'])
if __name__=='__main__':export()