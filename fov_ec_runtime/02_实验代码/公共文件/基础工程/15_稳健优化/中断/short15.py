"""Only evaluate rows where an attempted extension was interrupted."""
from pathlib import Path
import os,sys
P15=Path(__file__).resolve().parent
if str(P15) not in sys.path:sys.path.insert(0,str(P15))
import numpy as np
from scipy.special import expit,logit
class Short15:
    def __init__(self,fold):
        from mix15 import Model
        with np.load(P15/f'mix_{fold}.npz') as f:
            assert int(f['fold'])==fold
            self.model=Model(dict(f))
    def predict(self,xy,stop):
        from pixel import features,pixel,SW
        stop=np.asarray(stop)
        if stop.shape!=(len(xy),) or not np.isin(stop,SW).all():raise ValueError('Expected interrupted windows')
        out=np.empty((len(xy),4))
        for w in SW:
            ix=np.flatnonzero(stop==w)
            if not len(ix):continue
            for jj in np.array_split(ix,1+len(ix)//512):
                a=xy[jj,:w]
                if a.shape!=(len(jj),w,2) or not np.isfinite(a).all():raise ValueError('Incomplete coordinates')
                q,k,ext,rad=features(a)
                out[jj]=self.model.predict(q,k,stop[jj],ext,rad,pixel(a))
        return out
def _odds(x):return logit(np.clip(x,1.e-7,1.-1.e-7))
def combine15(old14,obs,aux,scale,extra,rank=True):
    """Only use missing-extension indicators, previous priors, fold constants and new prefix predictions."""
    h=np.asarray(obs['lost'],bool)
    out=np.array(old14,dtype=float,copy=True)
    if not h.any():return out
    b,_,early,late=np.asarray(extra)[h].T
    if not np.isfinite([b,early,late]).all():raise ValueError('Missing attempted extension forecasts')
    s=_odds(out[h]);cut=np.broadcast_to(obs['cut'],h.shape)[h];q=_odds(cut)
    odds=_odds(b);slope=np.broadcast_to(scale,h.shape)[h]
    nova=.25*_odds(obs['dual'][h])+.75*np.where(odds<0,slope*odds,odds)
    nova=nova-.5*(1.-b)*np.tanh(abs(nova-q))
    # All three duration summaries must support the low-probability correction.
    unanimous=np.maximum.reduce([b,early,late])<.20*cut
    z=s+.50*unanimous*np.minimum(0.,np.clip(nova-s,-1.,1.))
    if rank:
        loc=.5*(nova+odds)
        moved=z+.75*np.tanh(abs(z-q))*np.tanh(loc-z)
        assert np.array_equal(moved>=q,z>=q)
        z=moved
    out[h]=expit(z)
    return out
