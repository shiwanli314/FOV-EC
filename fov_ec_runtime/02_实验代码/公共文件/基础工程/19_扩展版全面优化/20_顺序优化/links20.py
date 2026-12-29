"""Estimate end-time probabilities with permutation-invariant distances to other paid 31-point prefixes."""
from paths20 import *
from time import perf_counter
def relations(query,first,ids):
    # ids are used solely to exclude self. No assumption of absolute time synchronization.
    assert first.shape[1]==31 and query.shape[1]>=31 and np.isfinite(first).all() and np.isfinite(query).all()
    z=query[:,:,0]+1j*query[:,:,1];a=first[:,:,0]+1j*first[:,:,1]
    n=len(a);w=z.shape[1];cols=[]
    me=(np.arange(len(z)),np.asarray(ids,dtype=int))
    def closest(d):
        d[me]=1.e4
        cols.extend([np.log1p(d.min(1).clip(max=150)),np.exp(-d/5).sum(1),np.exp(-d/20).sum(1)])
    # Evidence that a track entered near the image edge, or near an existing trajectory.
    start=z[:,:4].mean(1)
    b=a[:,:4].mean(1)
    at=z[:,-4:].mean(1)
    edge=lambda y:np.minimum.reduce([y.real,y.imag,639-y.real,479-y.imag])
    vel=(at-z[:,-14:-10].mean(1))/10
    start_v=(z[:,10:14].mean(1)-start)/10
    cols.extend([np.log1p(edge(start).clip(0)),np.log1p(edge(at).clip(0)),abs(vel),abs(start_v),
                 ((edge(start+start_v*5)-edge(start))/5),edge(at+vel*10)-edge(at)])
    for x in [start,at]:
        closest(abs(x[:,None]-b))
        closest(abs(x[:,None,None]-a[None,:,::3]).min(2))
    pair=abs(z[:,None,:31]-a[None,:,:])
    closest(pair.min(2))
    closest(pair.mean(2))
    closest(np.min(abs(start[:,None,None]-a[None,:,8::4]),axis=2))
    # Distances to plausible continuations and to their reverse projections.
    for x,dv in [(at,vel),(at,(at-z[:,-9:-5].mean(1))/5.),(at,(at-z[:,-21:-17].mean(1))/17.),(start,-start_v)]:
        edge_vals=[]
        for steps in [[3,6,10,14],[17,22,28,35],[40,50,65]]:
            curve=x[:,None]+dv[:,None]*np.array(steps)
            closest(abs(curve[:,None,:]-b[None,:,None]).min(2))
            edge_vals.append(np.tanh(edge(curve).min(1)/10))
        cols.extend(edge_vals)
    # Approach to nearby first-window paths and the probability of an impending gap.
    v2=(a[:,10:14].mean(1)-b)/10
    for tm in [0,6,14,24]:
        shift=at[:,None]+tm*vel[:,None]-b[None,:]
        dist=abs(shift)
        for dv in [abs(vel[:,None]-v2),abs(vel[:,None]+v2)]:
            closest(dist+dv*5)
    for point in [0,5,10,16,26]:
        dv=at[:,None]+point*vel[:,None]-a[:,point:point+4].mean(1)[None,:]
        closest(abs(dv))
    return np.column_stack(cols).astype('f')
def rel_cache():
    t=perf_counter()
    r=original()
    with np.load(ROOT/'17_扩展版深度优化/终点/seq.npz') as f:
        xy=f['xy'];np.testing.assert_array_equal(f['n'],r.length.clip(upper=119))
    with np.load(ROOT/'18_扩展版再优化/缓存/kin.npz') as f:
        ix,w=f['ix'],f['w']
        np.testing.assert_array_equal(f['row'],r.row)
    mat=None
    ind=np.full((6,len(r)),-1)
    ind=ind.astype(int)
    ind[(w-31)//15,ix]=np.arange(len(ix))
    for _,idx in r.groupby(['ID1','ID2'],sort=False).indices.items():
        first=xy[idx,:31]
        for j in range(6):
            take=np.flatnonzero(ind[j,idx]>=0)
            if not len(take):continue
            vals=relations(xy[idx[take],:31+15*j],first,take)
            if mat is None:mat=np.full((len(w),vals.shape[1]),np.nan,'f')
            mat[ind[j,idx[take]]]=vals
    assert np.isfinite(mat).all()
    np.savez(P/'relations.npz',w=w,ix=ix,data=mat)
    print('relations',mat.shape,round(perf_counter()-t,2),flush=True)
if __name__=='__main__':rel_cache()
