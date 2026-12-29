"""Rolling physical features. Inputs are a purchased prefix and shared 31-point context."""
from common17 import *
from proposed import BOARS,W
from locked15 import load,roster,study
from pixel import pixel,apply_pixel
from geometry import xyz
from joint15 import field31
def history(x,peer):
    # Per-track dynamics with left-aligned, trailing summaries; no padding beyond current stop.
    n,w=x.shape[:2]
    z=x[:,:,0].astype(float)+1j*x[:,:,1]
    d=np.diff(z,axis=1);v=abs(d)
    u=(z[:,12:]-z[:,2:-10])/10
    h=abs(d[:,11:].real*(1+1j)+u)
    path=np.cumsum(u[:,1:],1);r=abs(path);pos=path[:,-1]
    radial=pos/(abs(pos)+.001)
    def m(a):return a.mean(1)
    def proj(y):return y*radial.conj()
    def edge(c):return np.minimum.reduce([c.real,c.imag,639.-c.real,479.-c.imag])
    feats=[np.log1p(np.maximum(0.,edge(z[:,-1]))),np.log1p(np.maximum(0.,edge(z[:,0])))]
    for dur in [5,11,18]:
        vel=m(u[:,-dur:]);s=proj(vel)
        fast=proj(d[:,-dur:].mean(1))
        a=m(z[:,-5:])
        feats.extend([abs(vel),s.real,abs(s.imag),fast.real,abs(fast.imag),
                      np.tanh(edge(a+vel*12)/8),np.tanh(edge(a+vel*40)/10),
                      r.max(1)-r[:,-dur:].max(1)])
    for a in (v,abs(d.real),h,abs(u)):
        avg=m(a);dev=a.std(1)
        feats.extend([avg,dev,dev/(avg+.25),m(a[:,-4:])-avg,m(a[:,-10:])-avg,m(a[:,-18:])-avg,
                     m(a[:,-8:])-m(a[:,-16:-8]),m(np.abs(np.diff(a,axis=1)))])
        for lag in (2,4,7):
            feats.append(m((a[:,lag:]-avg[:,None])*(a[:,:-lag]-avg[:,None]))/(dev**2+.01))
    # Quantised coordinates: periodic reversals, directional coherence and path bending.
    for a in (d,u):
        speed=m(abs(a)**2)
        for lag in [1,3,7,11,15]:
            c=m(a[:,lag:]*a[:,:-lag].conj())/(speed+.01)
            feats.extend([c.real,abs(c.imag)])
    for k in [5,9,15]:
        b=u[:,k:]*u[:,:-k].conj()
        rate=m(b);tail=m(b[:,-7:])
        feats.extend([abs(rate),abs(tail),np.angle(rate)*np.imag(proj(u[:,-6:].mean(1))),
                 np.angle(tail)*np.imag(proj(u[:,-6:].mean(1)))])
    return np.column_stack([peer,*feats]).astype('f')
def cal16(i):
    with np.load(SRC16/'权重'/f'end_{i}.npz') as f:
        assert int(f['fold'])==i
        return {k:f[k] for k in ('mu','sd','weight')}
def encode(q,k,px,h,w,cal):
    v,a,p=apply_pixel(q,px,cal).T
    peak,end,omega,speed,f,s=k[:,:6].T
    # Emulate three endpoints (imminent interruption, a later one, full record).
    gap=119-w
    left=np.column_stack([np.minimum(gap,6.),np.minimum(gap,14.+(gap-14.)*.4),gap])
    n=w[:,None]+left;frac=left/(n-12)
    units=np.sqrt(55./(w-10))[:,None]
    velocity=(f+1j*s)[:,None]
    def at(d):
        phase=omega[:,None]*d
        return abs(end[:,None]+velocity*np.exp(1j*omega[:,None]*3)*d*np.exp(.5j*phase)*np.sinc(phase/(2*np.pi)))
    arc=np.maximum.reduce([at(left*c) for c in (.25,.5,.75,1.)])
    line=abs(end[:,None]+velocity*left)
    base=peak[:,None]*76.8/(n-12.)
    da=np.maximum(arc-peak[:,None],0)*76.8/(n-12.)
    dl=np.maximum(line-peak[:,None],0)*76.8/(n-12.)
    v0,a0,p0=[np.broadcast_to(t[:,None],frac.shape) for t in [v,a,p]]
    root=np.broadcast_to(units,frac.shape)
    paths=np.stack([v0,a0,p0,base,da,dl,frac,root],axis=2)
    w0=np.broadcast_to(w[:,None],frac.shape)
    U=1.5*root+10*frac
    hints=np.stack([(v0-97)/(3*root+14*frac),(a0-3.5)/(.14*root+.6*frac),
        (.71*v0-p0)/(3*root+14*frac),(.32*v0-base)/U,(.32*v0-base-da)/U,(.32*v0-base-dl)/U,
        frac,left/88.,n/119.,w0/119.,da/U,dl/U,(n==119)],axis=2).clip(-5,5)
    now=peak*76.8/(w-12.)
    margin=np.column_stack([(v-97)/6.,(a-3.5)/.3,(.32*v-now)/6,(.71*v-p)/7])
    x=np.column_stack([v,a,p,now,v-a*24,v-q[:,0],a-q[:,1],p-q[:,2],w/119.,margin,margin.clip(-2,2),
                      np.sort(margin,1),k[:,:36],q[:,3:17],h,hints[:,2,:6],hints[:,0,3:6]])
    return x.astype('f'),paths.astype('f'),hints.astype('f')
def prepare():
    r=roster()
    with np.load(ROOT17/'13_主模型优化'/'缓存'/'prefixes.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row);xy=f['xy']
    peer=np.empty((len(r),29))
    for g in r.groupby(['ID1','ID2']).indices.values():peer[g]=field31(xy[g,:31])
    with np.load(ROOT17/'14_深度优化'/'缓存'/'wave.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        ix,w,q,k=(f[t] for t in ['ix','w','q','k'])
    assert np.array_equal(np.sort((w.astype(int)*len(r)+ix)),np.sort(np.concatenate([a*len(r)+np.flatnonzero(np.isfinite(xy[:,a-1,0])) for a in W])))
    out={}
    for size in W:
        for rows in np.array_split(np.flatnonzero(w==size),1+int(np.sum(w==size))//512):
            g=ix[rows]
            data=xy[g,:size]
            t1,t2=xyz(data);np.testing.assert_allclose(t1,q[rows],atol=1.e-5);np.testing.assert_allclose(t2,k[rows],atol=1.e-5)
            for key,val in [('px',pixel(data)),('h',history(data,peer[g]))]:
                if key not in out:out[key]=np.empty((len(w),val.shape[1]),dtype='f')
                out[key][rows]=val
        print('w',size,flush=True)
    np.savez(CACHE17/'prefix17.npz',row=r.row,ix=ix,w=w,q=q,k=k,**out)
if __name__=='__main__':prepare()