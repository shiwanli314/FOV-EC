"""Time-to-end modelling for all five standard windows and an optional purchased sixth window."""
from later18 import *
from locked15 import roster,study
from torch import nn
from torch.nn import functional as F
from pixel import apply_pixel
from features17 import history
@torch.inference_mode()
def priors(m,x,n):
    assert len(n)==len(x) and np.all((n>=31)&(n<=106)) and x.shape[1]>=max(n)
    pred=np.zeros((len(n),9))
    for ids in np.array_split(np.arange(len(n)),1+len(n)//256):
        t=n[ids];row,col=np.where(np.arange(106)[None,:]<t[:,None])
        xy=np.zeros((len(t),119,2),'f')
        xy[row,col]=x[ids[row],col]
        assert np.isfinite(xy).all()
        features,base=make_input(xy,t)
        a=torch.from_numpy(features.astype('f2')).float()
        b=torch.from_numpy(base);w=torch.from_numpy(t.astype('i4'))
        for net in m.nets:
            target,sd,p=net(a,b,w)
            pred[ids]+=torch.column_stack([target,sd,p.sigmoid()]).numpy()
    return pred/len(m.nets)

ALL_W=(*W,106)
def view17(i,xy,context,w,local):
    n=np.full(len(xy),w)
    q,k=xyz(xy)
    px=pixel(xy);vel=apply_pixel(q,px,cal16(i))
    details=priors(local,xy,n)
    hist=history(xy,context)
    return design18(q,k,hist,details,vel,n)
def design18(q,k,hist,local,vel,n):
    # Velocity and ALH predictors learnt only on the four training animals.
    v,a,p=(.5*(local[:,:3]+vel)).T
    sdv,sda,sdp,sdr=local[:,4:8].T
    peak,end,omega,spd,u,l=k[:,:6].T
    r=peak*76.8/(n-12.)
    err=vel-local[:,:3]
    margin=np.column_stack([(v-97)/sdv,(a-3.5)/sda,(.32*v-r)/(sdr+.32*sdv),(.71*v-p)/(sdp+.71*sdv)])
    # Predict at discrete remaining durations, terminating with an atom at the end of recording.
    left=119-n
    h=np.column_stack([np.rint(left*t) for t in (0.08,.32,.64,.91,1.)])
    def path_at(s):
        phase=omega[:,None]*s
        veld=(u+1j*l)[:,None]*np.exp(3j*omega[:,None])
        return np.abs(end[:,None]+s*veld*np.exp(.5j*phase)*np.sinc(phase/(2*np.pi)))
    arc=np.maximum.reduce([path_at(h*t) for t in (.25,.5,.75,1)])
    line=abs(end[:,None]+(u+1j*l)[:,None]*h)
    gain=76.8/(n[:,None]+h-12)
    base=peak[:,None]*gain
    curve=np.maximum(arc-peak[:,None],0.)*gain
    flat=np.maximum(line-peak[:,None],0.)*gain
    def expand(x):return np.broadcast_to(x[:,None],h.shape)
    g=h/(n[:,None]+h-12);f=h/(n[:,None]+h-1)
    vals=[expand(x) for x in (v,a,p,sdv,sda,sdp,sdr)]
    paths=np.stack([*vals,base,curve,flat,f,g],2)
    V,A,P=vals[:3];lin=(.32*V-base)
    shape=np.stack([f,g,h/88.,(h==left[:,None]),expand(n/119.),(V-97)/(vals[3]+14*f),(A-3.5)/(vals[4]+.8*g),
              (.71*V-P)/(3+18*g),lin/(1+12*g),(lin-curve)/(1+12*g),(lin-flat)/(1+12*g)],2)
    dense=np.column_stack([v,a,p,r,n/119.,v-24*a,err,local[:,4:],vel-q[:,:3],margin.clip(-5,5),np.sort(margin,1),
               k[:,:45],q[:,3:17],hist,shape[:,0,8:],shape[:,-1,8:]])
    return dense.astype('f'),paths.astype('f'),shape.clip(-6,6).astype('f')
def build():
    r=roster();xy=coordinates(r)
    peers=np.empty((len(r),29))
    for u in r.groupby(['ID1','ID2']).indices.values():peers[u]=field31(xy[u,:31])
    with np.load(P17/'缓存'/'prefix17.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        ix,w,q,k,px,hs=[f[key] for key in ['ix','w','q','k','px','h']]
    g=np.flatnonzero(r.length>=106);x=xy[g]
    q1,k1=xyz(x);px1=pixel(x);hs1=history(x,peers[g])
    ix=np.r_[ix,g];w=np.r_[w,np.full(len(g),106)].astype(int)
    q,k,px,hs=[np.vstack(pair) for pair in [(q,q1),(k,k1),(px,px1),(hs,hs1)]]
    np.savez(CACHE18/'kin.npz',row=r.row,ix=ix,w=w,q=q,k=k,px=px,hist=hs)
    for i,animal in enumerate(BOARS):
        net=End17(i);out=np.empty((len(ix),9))
        for ids in np.array_split(np.arange(len(ix)),75):out[ids]=priors(net,xy[ix[ids]],w[ids])
        np.save(CACHE18/f'prior{i}.npy',out)
        print(animal,flush=True)
if __name__=='__main__':build()
