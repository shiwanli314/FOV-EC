"""Single-constraint check on confirmed interruptions. No change to the observation policy."""
from pathlib import Path
import numpy as np
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
UP=HERE.parents[2]/'18_扩展版再优化'/'终点'

def revise21(prior,local,mean,sd,margin=2.):
    v,a,p,r=np.asarray(mean,float).T
    sv,sa,sp,sr=np.asarray(sd,float).T
    support=np.minimum.reduce([(a-3.5)/sa,(.71*v-p)/np.hypot(.71*sv,sp),(.32*v-r)/np.hypot(.32*sv,sr)])
    # Incorporate stronger local evidence only when the other three rules have ample slack.
    z=logit(np.clip(prior,1.e-7,1.-1.e-7))
    diff=logit(np.clip(local,1.e-7,1.-1.e-7))-z
    use=(support>=margin)&(diff>0)&(prior>=1.e-7)&(prior<1.-1.e-7)
    return np.where(use,expit(z+np.minimum(diff,1.)),prior)

def cache21():
    """OOF replacement scores. Read only at a confirmed interruption, 61 <= seen < 91."""
    with np.load(UP/'scores_s.npz') as z:
        row=z['row'];score=z['prob'];local=z['local']
    with np.load(UP/'conv_193.npz') as z:
        np.testing.assert_array_equal(z['row'],row)
        mean=z['mu'];sd=z['sd']
    with np.load(UP.parents[1]/'17_扩展版深度优化'/'终点'/'x.npz') as z:
        np.testing.assert_array_equal(z['row'],row)
        n=z['n']
    ok=(n>=61)&(n<91)
    result=np.full(len(row),np.nan)
    result[ok]=revise21(score[ok],local[ok],mean[ok],sd[ok])
    assert np.isfinite(result[ok]).all()
    return result

def adjust21(conv,received,seen,old):
    """Pass the original End18 scorer and confirmed lost rows with 61 to 90 paid positions only."""
    import torch
    from conv18 import inputs
    n=np.asarray(seen,dtype='i4')
    old=np.asarray(old,float)
    assert (n>=61).all() and (n<91).all() and len(received)==len(n)==len(old)
    answer=old.copy()
    with torch.inference_mode():
        for j in np.array_split(np.arange(len(n)),1+len(n)//192):
            if not len(j):continue
            features,raw=inputs(received[j],n[j])
            logits,mean,sd,_=conv.net(torch.from_numpy(features).float(),torch.from_numpy(raw),torch.from_numpy(n[j]))
            answer[j]=revise21(old[j],expit(logits.numpy().astype(float)),mean.numpy(),sd.numpy())
    return answer
