"""Alternative ranking on the same decision set. No additional model weights."""
from end17b import End17 as Branch,DIR
import numpy as np
def fuse(conditional,endpoint,local,cut):
    p=.5*(conditional+endpoint)
    v=p+.5*np.clip(1-local/.3,0,1)*(local-p)
    bounded=np.where(v>=cut,np.maximum(cut,local),np.minimum(cut,local))
    score=.25*v+.75*bounded
    assert np.array_equal(score>=cut,v>=cut)
    return score
class End17(Branch):
    def predict(self,received,seen,conditional,endpoint):
        m=self.local(received,np.asarray(seen))
        return fuse(np.asarray(conditional),np.asarray(endpoint),m,self.cut)
def build():
    from grid import ROOT,source
    d=source()
    with np.load(DIR/'scores_b.npz') as f:
        np.testing.assert_array_equal(d['row'],f['row'])
        pred=f['local'];old=f['prob']
    cond=np.load(ROOT/'16_进阶优化/缓存/received.npz')['b1']
    terminal=np.load(ROOT/'16_进阶优化/缓存/end.npz')['prob']
    use=d['n']<91
    new=np.full(len(use),np.nan)
    new[use]=fuse(cond[use],terminal[use],pred[use],d['cut'][use])
    np.testing.assert_array_equal(new>=d['cut'],old>=d['cut'])
    np.savez_compressed(DIR/'scores_c.npz',row=d['row'],prob=new,local=pred)
if __name__=='__main__':build()