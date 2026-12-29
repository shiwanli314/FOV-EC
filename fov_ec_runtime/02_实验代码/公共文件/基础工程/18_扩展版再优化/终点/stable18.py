"""Local motion sensitivity with a small class-preserving log odds adjustment."""
from end18 import End18 as _Branch,DIR,DATA,expit,np
from scipy.special import logit
def fuse(p,m,sub,cut):
    v=np.where(sub[:,1]<0,np.minimum(p,m),p)
    z=logit(v.clip(1.e-7,1.-1.e-7));u=logit(m.clip(1.e-7,1.-1.e-7))
    score=expit(z+.25*np.tanh(abs(z-logit(cut)))*np.tanh(u-z))
    assert np.array_equal(score>=cut,v>=cut)
    return score
class End18(_Branch):
    def predict(self,received,seen,score17):
        m,terms=self.local(received,seen)
        return fuse(np.asarray(score17),m,terms,self.cut)
def build():
    with np.load(DIR/'scores.npz') as f:row=f['row'];prev=f['prob'];m=f['local'];sub=f['sub']
    with np.load(DATA/'x.npz') as f:
        np.testing.assert_array_equal(f['row'],row)
        cut=f['cut']
    with np.load(DATA/'scores_c.npz') as f:p=f['prob']
    use=np.isfinite(prev)
    out=np.full(len(prev),np.nan)
    out[use]=fuse(p[use],m[use],sub[use],cut[use])
    np.testing.assert_array_equal(out>=cut,prev>=cut)
    np.savez_compressed(DIR/'scores_s.npz',row=row,prob=out,local=m,sub=sub)
if __name__=='__main__':build()