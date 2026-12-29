"""Motion at one observed instant, plus a forecast evaluated at a *hypothetical* horizon."""
from frozen import *
def xyz(xy):
    assert np.isfinite(xy).all()
    n,w,_=xy.shape
    assert w>=31
    z=xy[:,:,0].astype(float)+1j*xy[:,:,1]
    d=np.diff(z,axis=1)
    speed=abs(d)
    u=(z[:,12:]-z[:,2:-10])/10
    h=abs(d[:,11:].real*(1+1j)+u)
    m=lambda x:x.mean(1)
    s=abs(u)
    # Velocity in the original axis convention of the source trajectory audit.
    x=[m(speed)*76.8,m(h)*2.56,m(s)*76.8]
    for a in [d.real,d.imag]:
        r=a[:,1:];v=a[:,:-1]
        x.extend([m(abs(a)),m(a==0),m(abs(a)==1),m(abs(a)==2),m(v*r<0),
                 m((r*v<0)&(abs(r)==1)),m((v+r==0)&(v!=0)),m(abs(v+r)),m(abs(v-r)),
                 m((abs(v)==1)&(r==0)),m((a[:,1:-1]==0)&(a[:,2:]*a[:,:-2]>0))])
    reverse=(d[:,1:]*d[:,:-1].conj()).real<0
    x.extend([m(speed==0),m(speed==1),m(speed<1.5),m(speed==2),m(speed>3),m(reverse),
             m((abs(d[:,1:]+d[:,:-1])==0)&reverse),m((speed[:,1:]==0)&(speed[:,:-1]==0)),
             m(abs(np.diff(u,axis=1))),m(s<.11),m(abs(u.real)),m(abs(u.imag)),
             m(abs(u.real-u.imag)),m(h<.25),m(h<.5),m(d[:,11:].real==0),
             m(abs(np.diff(h,axis=1))),speed[:,0]-m(speed),m(speed[:,:4])-m(speed)])
    for k in [2,3,6]:
        chord=abs(z[:,k:]-z[:,:-k])
        x.extend([m(chord==0),m(chord)/k])
    # After the first 12 displacements the smoothed track is measured from the first eligible position.
    path=np.column_stack([np.zeros(n),np.cumsum(u[:,1:],axis=1)])
    a=path[:,-1];r=abs(path);peak=r.max(1);end=abs(a)
    omega=np.angle(m(u[:,10:]*u[:,:-10].conj()))/10.
    velo=m(u[:,-7:])
    tail=velo*a.conj()/(end+.001)
    kx=[peak,end,omega,abs(velo),tail.real,tail.imag,peak-end,peak/(w-12),np.argmax(r,1)/(w-12),
        m(r)/(peak+.01),abs(m(u)),abs(m(d)),abs(omega),omega*tail.imag,abs(tail.imag)]
    for k in (3,7,12):
        v=m(u[:,-k:])
        t=v*a.conj()/(end+.01)
        kx.extend([abs(v),t.real,abs(t.imag),peak-r[:,:-k].max(1),end-r[:,-1-k],
             (np.maximum(peak,abs(a+v*7))-peak),m(s[:,-k:])-m(s)])
    for y in [speed,h,s,abs(d.real),abs(d.imag)]:
        kx.extend([y.std(1),m(abs(np.diff(y,axis=1))),m(y[:,-6:])-m(y),
               m(y[:,y.shape[1]//2:])-m(y),m(y[:,:6])-m(y)])
    for k in [1,3,5,8,12]:
        q=m(d[:,k:]*d[:,:-k].conj())/(m(speed**2)+.01)
        kx.extend([q.real,abs(q.imag)])
    return np.column_stack(x).astype('f'),np.column_stack(kx).astype('f')
def calibrate(x,y):
    mu=x.mean(0,dtype=float);sd=x.std(0,dtype=float).clip(.001)
    a=np.column_stack([np.ones(len(x)),((x-mu)/sd).clip(-6,6)])
    response=y-x[:,:3]
    weight=np.linalg.solve(a.T@a+np.diag(np.r_[.001,np.full(x.shape[1],48.)]),a.T@response)
    return dict(mu=mu,sd=sd,weight=weight)
def design(q,k,w,horizon,cal):
    v,a,p=(q[:,:3]+np.clip((q-cal['mu'])/cal['sd'],-6,6)@cal['weight'][1:]+cal['weight'][0]).T
    peak,end,omega,speed,forward,side=k[:,:6].T
    horizon=np.broadcast_to(horizon,w.shape)
    dt=horizon-w
    assert np.min(dt)>=0
    f=dt/(horizon-1.);g=dt/(horizon-12.)
    path=peak*76.8/(horizon-12.)
    v0=forward+1j*side
    # Project the end velocity, measuring the *largest* radius along the forecast.
    t=dt[:,None]*np.linspace(.1,1.,10)
    theta=omega[:,None]*t
    arc=abs(end[:,None]+v0[:,None]*t*np.exp(1j*(theta*.5+3*omega[:,None]))*np.sinc(theta*.5/np.pi)).max(1)
    sh=np.maximum(peak,arc)*76.8/(horizon-12.)
    straight=np.maximum(peak,abs(end+v0*dt))*76.8/(horizon-12.)
    unit=np.sqrt(60./(w-10))
    aux=np.column_stack([v,a,p,path,sh,f,g,unit])
    s=np.column_stack([(v-97)/(3*unit+17*f),(a-3.5)/(.14*unit+.9*g),(.32*v-path)/(1.3*unit+20*g),
            (.71*v-p)/(3*unit+15*g),(.32*v-sh)/(2*unit+16*g)])
    hints=np.column_stack([w/119.,(horizon-31)/88.,np.sqrt(g),dt/15.,1/(w-12),sh-path,
        straight-sh,v-24*a,p/(v.clip(25)),path/(v.clip(25)),.32*v-sh,.71*v-p,
        s.clip(max=0).sum(1),s.min(1)])
    x=np.column_stack([aux,s,hints,k,q[:,3:]])
    return x.astype('f'),aux.astype('f')
def dataset(r):
    file=CACHE/'geometry.npz'
    if not file.exists():
        tab=pd.read_csv(DETAIL/'linkage'/'linkage.csv')
        ix=r.row.values-1;df=tab.iloc[ix]
        assert np.array_equal(df.n,r.length) and np.array_equal(r.ID2,df.ID2)
        start=(tab.n.cumsum().values-tab.n.values)[ix]
        x0=pd.read_csv(ROOT/'02_原始数据'/'Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
        y=df[['VCL','ALH','VAP','VSL']].to_numpy('f')
        usable=r.valid.values & (r.length.values<=119)
        v,a,p,s=y[usable].T
        assert np.array_equal((v>97)&(a>3.5)&(.32*v>s)&(.71*v>p),r.y.values[usable])
        length=r.length.values
        # One extra short-window target per track and a second one for longer training traces.
        rng=np.random.default_rng(819)
        augment=np.maximum(31,length[:,None]-rng.integers(0,15,size=(len(r),2)))
        rows=[];windows=[];motion=[];other=[]
        for w in range(31,120):
            keep=(length>=w)&((w in W)|(usable&((length==w)|(augment==w).any(1))))
            for take in np.array_split(np.flatnonzero(keep),1+keep.sum()//1024):
                if len(take):
                    q,k=xyz(x0[start[take,None]+np.arange(w)])
                    rows.append(take);windows.append(np.full(len(take),w));motion.append(q);other.append(k)
        row=np.concatenate(rows);windows=np.concatenate(windows);q=np.vstack(motion);k=np.vstack(other)
        ends=np.flatnonzero((windows==length[row])&usable[row])
        assert len(ends)==usable.sum()
        np.testing.assert_allclose(q[ends,:3],df[['VCL_proxy','ALH_proxy','VAP_proxy']].values[row[ends]],rtol=.001,atol=.0001)
        np.savez(file,source=r.row.values,idx=row,w=windows,q=q,k=k,ends=ends,usable=usable,target=y)
    with np.load(file) as f:
        assert np.array_equal(f['source'],r.row)
        return dict(f)
if __name__=='__main__':
    a=dataset(roster());print([(k,v.shape) for k,v in a.items()])
