"""Blend two real-endpoint networks with the R18 five-bin forecast and the R17 local motion estimate."""
from duration19 import DIR,SRC,OLD,Prediction,Prior,geometry,design,np
from cohort19 import Prediction as Cohort
from scipy.special import expit
import sys
sys.path.insert(0,str(SRC))
from neural18 import Forecaster,End17
def combine(a,b,stage,motion):
    # Favor the trained five-bin estimate when the extrapolated lateral displacement is small.
    p=.5*(a[:,1]+b[:,1])
    mid=p+np.maximum(stage[:,1]-p,0.)*expit(-2.*a[:,6])
    # Uncertain radial progress limits evidence for continued straight travel.
    return mid+.5*expit(-a[:,7])*(motion-mid)
class Long19:
    def __init__(self,fold):
        self.net=Prediction(fold);self.peer=Cohort(fold);self.local=Prior(fold)
        self.five=Forecaster(fold);self.trace=End17(fold);self.cut=self.trace.cut
    def predict(self,x106,peer31):
        if not len(x106):return np.empty(0)
        xy=np.asarray(x106)
        assert xy.shape==(len(x106),106,2) and np.isfinite(xy).all()
        assert np.asarray(peer31).shape==(len(x106),29)
        n=np.full(len(xy),106)
        p=self.local.infer(xy,n)
        a,b=geometry(xy);X=design(a,b,p,n)
        first=self.net.predict(*X).astype(float)
        second=self.peer.predict(*X).astype(float)
        stage=self.five.predict(xy,peer31,self.trace).astype(float)
        return combine(first,second,stage,p[:,8].astype(float))
def build():
    from compare19 import data
    r,sets,a,l,q,old=data()
    with np.load(DIR/'cohort.npz') as f:b=f['scores']
    with np.load(DIR/'geom.npz') as f:ix=f['ix'];g=f['grp']
    with np.load(OLD/'x.npz') as f:animal=f['animal']
    motion=np.full(len(r),np.nan)
    for i in range(5):
        h=(animal[ix]==i)&(g==2)
        motion[ix[h]]=np.load(DIR/f'local_{i}.npy')[h,8]
    score=np.full(len(r),np.nan);use=sets['all']
    score[use]=combine(a[use],b[use],l[use],motion[use])
    assert np.array_equal(np.isfinite(score),use)
    np.savez_compressed(DIR/'long19b.npz',row=r.row.values,prob=score)
if __name__=='__main__':build()