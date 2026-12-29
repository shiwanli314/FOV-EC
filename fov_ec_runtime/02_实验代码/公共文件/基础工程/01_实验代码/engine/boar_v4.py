import os,sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit,logit
FOLDER=Path(__file__).resolve().parent
torch.set_num_threads(1)
EPS=1e-6
GRID={'medium':(.02,.02)}
def signals(xy):
 n,t,d=xy.shape
 z=xy[:,:,0]+1j*xy[:,:,1]
 z=z-z[:,0,None]
 m=lambda a:a.mean(axis=1)
 eps=1.e-5
 v=np.diff(z,axis=1)
 dist=abs(v)
 V=m(dist)
 T=t-1
 net=z[:,-1]/T
 lin=abs(net)/(V+eps)
 def avg(z,k):
  c=np.cumsum(np.pad(z,((0,0),(1,0))),axis=1)
  return (c[:,k:]-c[:,:-k])/k
 def dot(a,b):return (a*np.conj(b)).real
 base=[V,abs(net),lin,V-abs(net),dist.std(axis=1),np.mean(dist==0,axis=1)]
 local=[m(abs(np.diff(v,axis=1))),m(np.sqrt(dist**2+.5)),np.sqrt(m(dist**2)),m(abs(np.diff(v,axis=1))**.5),m(dist>1.5)]
 for k in [2,3,5,9,13]:
  vel=(z[:,k:]-z[:,:-k])/k
  w=m(abs(vel))
  local.extend([w,V-w,w/(V+eps)])
  if k%2:
   mu=avg(z,k)
   offset=z[:,k//2:-(k//2)]-mu
   u=mu[:,2:]-mu[:,:-2]
   lat=(offset[:,1:-1]*np.conj(u)).imag/(abs(u)+eps)
   local.extend([m(abs(offset)),m(abs(lat)),m(abs(np.diff(lat,axis=1)))])
 tail=[]
 for k in [T//2,T//3,10]:
  tailV=m(dist[:,-k:])
  late=(z[:,-1]-z[:,-k-1])/k
  tail.extend([tailV,abs(late),abs(late)/(tailV+eps),tailV-V,abs(late-net),abs(net*T+late*(118-T))/118])
 # Track at four timescales. Forecast net displacement by continuation or constant turn.
 curve=[]
 for k in [3,7,12,T//2]:
  a=(z[:,k:-k]-z[:,:-2*k])/k
  b=(z[:,2*k:]-z[:,k:-k])/k
  R=m(b*np.conj(a))
  rate=np.angle(R)/k
  coherence=abs(R)/(m(abs(a)*abs(b))+eps)
  course=m(abs(b))
  curve.extend([abs(rate),coherence,dot(R,1)/(m(abs(a)*abs(b))+eps),course*np.abs(np.sinc(118*rate/(2*np.pi)))])
 for w in [3,7]:
  sm=avg(z,w)
  a=sm[:,0];c=sm[:,-1];b=sm[:,(sm.shape[1]-1)//2]
  t0=(sm[:,6]-a)/6
  t1=(c-sm[:,-7])/6
  dr=(c-a)/(t-w)
  lead=(b-a)/(t-w)*2
  late=(c-b)/(t-w)*2
  curve.extend([abs(dr),abs(dr)/(V+eps),abs(lead-late),abs(t1-t0),abs(dr*T+(118-T)*t1)/118])
  for r in [.5,1.]:
   ang=np.angle(late*np.conj(lead))*r*2/(t-w)
   dt=118-T
   future=late*dt*np.exp(1j*ang*(dt/2+(t-w)/4))*np.sinc(dt*ang/(2*np.pi))
   curve.append(abs(future+net*T)/118)
 # compact well-conditioned features retained in all fits
 short=np.column_stack(base+local[:8]+[local[16],local[17],local[-5],local[-4],local[-3]]+tail[:6]+curve[-7:])
 extended=np.column_stack(base+local+tail+curve)
 return short,extended
def mean(x):return np.mean(x,axis=1)
def unit(x):return x/np.maximum(abs(x),EPS)
def rolling(x,k):
    cs=np.pad(x,((0,0),(1,0))).cumsum(1)
    return (cs[:,k:]-cs[:,:-k])/k
def integral(w,t):
    a=w*t*.5
    return t*np.exp(1j*a)*np.sinc(a/np.pi)

def extrapolate(z,seg,max_observed,projected_length,steps):
    """Posterior over turn rate, future maximum radius to a specified endpoint.
    The posterior is calculated for each trajectory separately."""
    t=z.shape[1]-1;h=steps-t
    rates=np.linspace(-.19,.19,49)
    tfit=np.arange(1-seg,1,dtype=float)[:,None]
    basis=integral(rates,tfit)
    anchors=basis.mean(0)
    basis-=anchors
    denom=np.maximum(np.sum(abs(basis)**2,axis=0),EPS)
    future_integrals=integral(rates,np.linspace(h/14,h,14)[:,None])
    ret=[]
    for start in range(0,len(z),256):
        r=z[start:start+256,-seg:]
        ref=max_observed[start:start+256,None]
        length=projected_length[start:start+256,None]
        cent=r.mean(1)[:,None]
        delta=r-cent
        var=mean(abs(delta)**2)[:,None]
        slope=delta@basis.conj()/denom
        pos=cent-slope*anchors
        err=np.maximum(var-abs(slope)**2*denom/seg,0)
        minE=err.min(1)[:,None]
        logw=-.5*(rates/.068)**2-.10*seg*(err-minE)/(.7+minE)
        pm=np.exp(logw-logw.max(1,keepdims=True))
        pm/=pm.sum(1)[:,None]
        def E(x):return np.sum(pm*x,axis=1)
        def S(x):return np.sqrt(E(abs(x-E(x)[:,None])**2))
        radius=abs(pos[:,None,:]+slope[:,None,:]*future_integrals)
        high=np.maximum(radius.max(1),ref)
        late=radius[:,-1,:]
        gain=(high-ref)/h
        ratio=high/(length+1.5)
        deficit=.32*length-high
        smooth=np.clip(deficit/(1.5+.05*h),-40.,40.)
        radial=unit(r[:,-1])
        velocity=E(slope)
        ret.append(np.column_stack([
         abs(E(rates)),S(rates),E(abs(rates)),np.sqrt(E(err)),np.sqrt(E(err)/(var[:,0]+EPS)),
         E(abs(slope)),S(slope),(velocity*radial.conj()).real,abs((velocity*radial.conj()).imag),
         E(gain),S(gain),E(high)/steps,S(high)/steps,E(late)/steps,E(high-late)/h,
         E(ratio),S(ratio),E(deficit)/(2.5+S(high)),E(1/(1+np.exp(-smooth))),
         E(np.clip(gain/.18,0.,1.))]))
    return np.concatenate(ret)

def features(p,steps=118):
    p=np.ascontiguousarray(p,dtype=float)
    assert p.ndim==3 and p.shape[1]>=25 and p.shape[1]<119 and p.shape[2]==2
    assert np.isfinite(p).all()
    z=p[...,0]+1j*p[...,1]
    z-=z[:,:1].copy()
    v=np.diff(z,axis=1)
    t=v.shape[1];h=steps-t
    speed=abs(v)
    path=speed.sum(1)
    time_weights=np.exp((np.arange(t)+1.-t)/10)
    late=np.average(speed,axis=1,weights=time_weights)
    projected=path+h*(.5*mean(speed)+.5*late)
    rad=abs(z)
    maxR=rad.max(1)
    smooth=rolling(z,5)
    softmax=abs(smooth-mean(z[:,:3])[:,None]).max(1)
    current=rad[:,-1]
    # Rotation-free excursions and normalized radial velocity near the cutoff.
    hist=[late,maxR/t,softmax/t,maxR/(path+EPS),current/(maxR+1.),
          (maxR-current)/t,(maxR-softmax),np.argmax(rad,axis=1)/t,
          mean(rad)/(maxR+1.),maxR/(projected+EPS),(.32*projected-maxR)/h,
          (maxR/0.32-path)/h,mean(speed)-maxR/t]
    for k in [t//2,15,7]:
        dz=(z[:,-1]-z[:,-1-k])/k
        vrel=dz*np.conj(unit(z[:,-1]))
        growth=(maxR-rad[:,:-k].max(1))/k
        inward=(maxR-mean(rad[:,-k:]))/k
        hist.extend([growth,inward,vrel.real,abs(vrel.imag),mean(speed[:,-k:]),
                     abs(dz),np.maximum(maxR,abs(z[:,-1]+dz*h))/(projected+EPS)])
    # Correct for low pixel resolution using the first few displacement moments.
    for k in (1,3,6,12):
        dv=(z[:,k:]-z[:,:-k])/k
        hist.extend([abs(dv).std(1),mean(abs(dv)),mean(speed)-mean(abs(dv))])
    for k in (2,4,8):
        ac=mean(v[:,k:]*np.conj(v[:,:-k]))/(mean(abs(v)**2)+EPS)
        hist.extend([ac.real,abs(ac.imag)])
    # Forecast the maximum distance instead of only the endpoint of a fitted arc.
    prefix=signals(p)[0]
    new=np.column_stack(hist)
    broad=extrapolate(z,t+1,maxR,projected,steps)
    narrow=extrapolate(z,max(19,t//2+1),maxR,projected,steps)
    x=np.column_stack([prefix,new,broad,narrow])
    base=np.column_stack([path/steps,(maxR*.60+softmax*.40)/steps])
    assert np.isfinite(x).all() and np.isfinite(base).all()
    return x,base


def design(xy,steps=118):
    n,w,_=xy.shape
    x,b=features(xy,steps)
    z=xy[...,0]+1j*xy[...,1]
    z=z-z[:,0,None]
    tail=[]
    for k in [1,3,7,13]:
        sm=rolling(z,k);D=abs(sm-sm[:,0,None])
        dv=np.diff(sm,axis=1)
        u=abs(dv)
        tail.extend([D.max(1)/(w-k), (D.max(1)-D[:,-1])/(w-k),
          mean(u),mean(abs(np.diff(dv,axis=1))),u[:,-10:].mean(1),
          (D.max(1)-D.mean(1))/(w-k)])
    horizon=np.full(n,(steps+1-w)/steps)
    return np.column_stack([x,*tail,horizon]),np.column_stack([b,horizon])

def canonical(xy):
    # Choose a canonical quarter-turn based on the first nonzero displacement.
    # Avoid ambiguous signed pi in v2's constant-turn features at antipodal chords.
    u=xy-xy[:,:1]
    a=u[np.arange(len(u)),np.argmax(np.any(u!=0,axis=2),axis=1)]
    x,y=a.T
    vertical=(abs(y)>abs(x))|((abs(y)==abs(x))&(x*y<0))
    v=np.where(vertical[:,None,None],np.stack([u[:,:,1],-u[:,:,0]],axis=2),u)
    out=np.where((np.where(vertical,y,x)<0)[:,None,None],-v,v)
    out[out==0]=0.
    return out

def joint_input(p):
    xy=canonical(np.ascontiguousarray(p,dtype=float))
    x,b=design(xy)
    z=xy[:,:,0]+1j*xy[:,:,1]
    v=np.diff(z,axis=1)
    vel=abs(v)
    n,t=v.shape
    h=118-t
    r=abs(z)
    peak=r.max(1)
    sm=rolling(z,3)
    stop=sm[:,-1]
    axis=stop/np.maximum(abs(stop),1e-6)
    extra=[]
    # Extrapolate local smoothed chords and quantify recent changes in heading,
    # radial distance and oscillation. No extrapolated point is read from data.
    for k in (7,14):
        last=(stop-sm[:,-1-k])/k
        prev=(sm[:,-1-k]-sm[:,-1-2*k])/k
        turn=last*prev.conj()
        rate=np.where(abs(turn)>.01,np.angle(turn)/k,0.)
        dt=np.linspace(0,h+1,10)
        a=.375*rate[:,None]
        drift=last[:,None]*dt*np.exp(1j*a*(dt+k))*np.sinc(a*dt/np.pi)
        high=np.maximum(peak,abs(stop[:,None]+drift).max(1))
        rel=last*axis.conj()
        step=vel[:,-k:]
        extra.extend([rel.real,abs(rel.imag),abs(last),abs(last-prev),
                      abs(rate),rate*rel.imag,(high-peak)/h,(peak-abs(stop))/h,
                      (step.mean(1)-vel.mean(1)),step.std(1),
                      (step==0).mean(1),abs(np.diff(v[:,-k:],axis=1)).mean(1)])
    # Relative to the current peak, measure how trajectories turned over
    # in the past; quantities below are within-prefix and per-track.
    for k in (5,13):
        q=rolling(z,k)
        rr=abs(q-q[:,:1])
        dr=np.diff(rr,axis=1)
        dv=np.diff(q,axis=1)
        extra.extend([np.maximum(-dr,0).mean(1),dr.std(1),
                      abs(np.diff(dv,axis=1)).mean(1),
                      (abs(dv)-dr).mean(1)])
    feats=np.column_stack([x,*extra])
    assert np.isfinite(feats).all()
    # Observed average speed and maximum radius in raw units.
    b[:,0]=vel.mean(1)
    b[:,1]=(.79*peak+.21*abs(sm-sm[:,:1]).max(1))/118.
    return feats,b

def geometry(xy):
    """Same per-track measurements on a supplied prefix or a fitting track."""
    z=xy[...,0]+1j*xy[...,1]
    z=z-z[:,:1]
    t=z.shape[1]-1
    v=np.diff(z,axis=1)
    speed=abs(v)
    mean=lambda q:q.mean(1)
    motion=[mean(speed),mean(speed==0),mean(abs(np.diff(v,axis=1))),
            mean(np.sqrt(speed**2+.5)),speed.std(1),mean(abs(v.real)+abs(v.imag))]
    for k in (2,3,5):
        motion.append(mean(abs(z[:,k:]-z[:,:-k]))/k)
    smoothed=[]
    radial=[abs(z).max(1)/t,abs(z[:,-1])/t]
    lateral=[]
    for k in (3,5,7,9,13,17):
        q=rolling(z,k)
        smoothed.append(mean(abs(np.diff(q,axis=1))))
        if k<=9:
            radial.extend([abs(q).max(1)/t,abs(z-q[:,:1]).max(1)/t,
                           abs(q-q[:,:1]).max(1)/t,abs(q[:,-1]-q[:,0])/t])
        offset=z[:,k//2:-(k//2)]-q
        axis=q[:,2:]-q[:,:-2]
        side=abs((offset[:,1:-1]*axis.conj()).imag)/np.maximum(abs(axis),1.e-6)
        lateral.extend([mean(abs(offset)),abs(offset).max(1),mean(side),side.max(1),
                        mean(abs(np.diff(offset,axis=1)))])
    vals=np.column_stack([*motion,*smoothed,*radial,*lateral])
    assert vals.shape[1]==63 and np.isfinite(vals).all()
    return vals

def map_design(xy):
    x,b=joint_input(xy)
    return x,np.column_stack([geometry(xy),b[:,2]])

def _design(p, prev, mode):
    cols = [np.ones(len(p)),logit(np.clip(p,1.e-8,1.-1.e-8))]
    if mode == "history" and prev is not None:
        cols.append(logit(np.clip(prev,1.e-8,1.-1.e-8)))
    return np.stack(cols,axis=-1)


def _exits(priority, limit, share):
    mass = priority.cumsum()
    return min(limit, int(np.searchsorted(mass, share*mass[-1],side="right")))


def replay(n, read, config):
    """Return allocated lengths and last visible unmodified probabilities."""
    if n < 1:
        raise ValueError("A batch must be non-empty")
    mode, _, ratio = config["name"].split("_")
    q1,q2 = GRID[ratio]
    length, terminal = np.empty(n,np.int16),np.empty(n,float)
    ix, prev = np.arange(n), None
    for w in (31,46,61,91):
        if not ix.size:
            break
        p = np.asarray(read(w,ix),float)
        if p.shape != ix.shape or not np.all((0 <= p) & (p <= 1)):
            raise ValueError(f"Invalid scores for width {w}")
        length[ix],terminal[ix] = w,p
        if w == 91:
            break
        priority = expit(_design(p,prev,mode) @ config["coeff"][w])
        order = np.argsort(priority,kind="stable")
        if w == 31:
            a = _exits(priority[order], n//2, q1)
            drop = a
        elif w == 46:
            b = _exits(priority[order], 2*((n-2*a)//3), q2)//2*2
            drop = b
        else:
            drop = len(ix) - (a+b//2)
        assert 0 <= drop <= len(ix)
        stay = order[drop:]
        ix,prev = ix[stay],p[stay]
    assert int(length.sum()) == 61*n
    return length,terminal



import policy4
WINDOWS=policy4.WINDOWS
def observe(xy):
    # No fit statistics or labels. Reference projections in cjoint have a fixed 119-point horizon.
    p=canonical(np.ascontiguousarray(xy,dtype=float))
    x,b=map_design(p)
    z=p[...,0]+1j*p[...,1]
    t=z.shape[1]-1
    v=np.diff(z,axis=1)
    sm=rolling(z,14)
    sm-=sm[:,:1].copy()
    r=abs(sm)
    peak=r.max(1)
    now=r[:,-1]
    t0=t-13
    v0=np.diff(sm,axis=1)
    ur=unit(sm[:,-1])
    hist=[peak/t0,now/t0,(peak-now)/t0,r.mean(1)/np.maximum(.5,peak),
          np.argmax(r,axis=1)/t0,(r[:,-1]-peak),abs(v0).mean(1),abs(v0).std(1)]
    end=[]
    for k in (5,8,t0//2):
        dr=(sm[:,-1]-sm[:,-k-1])/k
        prev=(sm[:,-k-1]-sm[:,-2*k-1])/k
        a=dr*ur.conj()
        q=dr*prev.conj()
        turns=np.arctan2(q.imag,q.real)/k
        hist.extend([abs(dr),abs(prev),a.real,abs(a.imag),abs(dr-prev),
                     turns*a.imag,abs(turns), (peak-r[:,:-k].max(1))/k,
                     (now-r[:,-k-1])/k,(now-r[:,-k:].mean(1))/k])
        end.extend([a.real,abs(a.imag),abs(turns),turns*a.imag])
    # Short-term side-to-side oscillation across frequencies in the moving frame.
    win=np.hanning(t)
    power=abs(np.fft.fft((v-v.mean(1,keepdims=True))*win,128,axis=1))**2
    power=power[:,1:65]+power[:,:63:-1]
    frac=power/(power.sum(1,keepdims=True)+1.e-6)
    hist.extend([frac.max(1),frac.argmax(1)/64,(frac*np.arange(1,65)).sum(1)/64])
    for i,j in ((0,4),(4,8),(8,14),(14,20),(20,27),(27,35),(35,46),(46,64)):
        hist.append(frac[:,i:j].sum(1))
    # Sequence of raw velocities, in the evolving local heading frame.
    # 12 overlapping 16-interval blocks with learned local filters.
    starts=np.rint(np.linspace(0,t-16,12)).astype(int)
    vv=v[:,starts[:,None]+np.arange(16)]
    trend=vv@np.hanning(16)/7.5
    # Stabilize degenerate windows with a fallback direction.
    ref=unit(np.where(abs(trend)>1.e-4,trend,vv[:,:,0]+.001))
    uv=vv*ref[:,:,None].conj()
    seq=np.concatenate([uv.real,uv.imag],axis=2)
    return (np.column_stack([x,*hist]).astype('f'),
            np.column_stack([b[:,:-1],peak,now,np.full(len(p),t+1),*end]).astype('f'),
            seq.astype('f'))

def transform(x,b,fit,alpha,n=119):
    V,S,A,P=(b[:,:63]@fit[:-1]+fit[-1]).T
    V=V.clip(1,400);A=A.clip(0,20);P=P.clip(0,300)
    peak,now,w=b[:,63:66].T
    f=(n-w)/(n-1)
    fs=(n-w)/(n-14)
    s0=alpha*peak/(n-14)
    scur=alpha*now/(n-14)
    lead=b[:,66]
    hints=np.column_stack([V,S,A,P,s0,.32*V-s0,.71*V-P,V-P,f,fs,
            (.32*V-s0)/fs, (scur-s0)/fs,(.32*V-scur)/fs-alpha*lead])
    return (np.concatenate([x,hints],axis=1).astype('f'),
            np.column_stack([V,s0,A,P,f,fs]).astype('f'))

class Mixture(nn.Module):
    def __init__(self,d,wave=False,model='L4Mix'):
        super().__init__()
        self.wave=wave
        self.model=model
        self.wavenet=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.gate=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Dropout(.16))
        self.trunk=nn.Sequential(nn.Linear(d,88),nn.SiLU(),nn.Dropout(.14))
        self.head=nn.Sequential(nn.Linear(112,48),nn.SiLU(),nn.Linear(48,39))
        self.register_buffer('logq',((torch.arange(12,dtype=torch.float32)+.5)/12.).log(),persistent=False)
        for name,arr in dict(loc=[0.,.75,1.85,0.,0.],scale=[.08,.65,.73,.55,.70],
                             adjust=[.05,.46,.7,.91,1.],sign=[1.,1.,1.,-1.,1.]).items():
            self.register_buffer(name,torch.tensor(arr),persistent=False)
    def forward(self,x,b,wave=None):
        h=self.trunk(x)
        if self.wave:
            local=self.wavenet(wave)
            coded=self.gate(torch.cat([local.mean(1),local[:,-4:].mean(1),local.std(1,correction=0)],axis=1))
        else:
            coded=h.new_zeros((len(h),24))
        u=self.head(torch.cat([h,coded],axis=1))
        v0,s0,a0,p0,f,fs=b.unbind(1)
        v=v0+f*24.*u[:,0]
        sv=(.09+F.softplus(u[:,1]-.64))*(6.+22.*f)
        passV=(v-97.)/sv
        # Components 0..2 describe small, moderate and large smoothed radial extension.
        # Remaining coordinates represent ALH and average-path velocity.
        loc=self.loc+self.adjust*u[:,2:7]
        sig=.025+self.scale*F.softplus(u[:,7:12]-.66)
        rho=.85*torch.tanh(u[:,12:17])
        if self.model=='L4Static':
            # A matched single-distribution control. All three components coincide.
            loc,sig,rho=(torch.cat([v[:,1:2].expand(-1,3),v[:,3:]],dim=1) for v in (loc,sig,rho))
        logits=u[:,17:20]
        K=logits.shape[1]
        logweight=F.log_softmax(logits,dim=1)
        # All extension regimes share a common threshold but have distinct scales.
        norm=torch.stack([fs*22.,.24+f*.82,(f+.1)*22.],axis=1)
        shift=torch.stack([s0,a0,p0],axis=1)
        scale=torch.cat([norm[:,:1].expand(-1,K),norm[:,1:]],axis=1)
        center=torch.cat([shift[:,:1].expand(-1,K),shift[:,1:]],axis=1)
        mu=center+scale*loc
        sigma=scale*sig
        # Quadrature over conditional VCL survival values given VCL > 97.
        lpv=F.logsigmoid(passV)
        lq=lpv[:,None]+self.logq
        z=torch.log(-torch.expm1(lq))-lq
        vd=v[:,None]+sv[:,None]*z
        limit=torch.stack([.32*vd]*K+[vd*0+3.5,.71*vd],axis=2)
        prob=F.logsigmoid(self.sign*((limit-mu[:,None])/sigma[:,None]-rho[:,None]*z.clamp(-7,7)[:,:,None]))
        if not self.training:
            # Avoid cancellation at logit > 8 during inference.
            prob=prob.double()
            logweight=F.log_softmax(logits.double(),dim=1)
            lpv=lpv.double()
        clp=torch.logsumexp(prob[:,:,:K]+logweight[:,None],axis=2)+prob[:,:,K:].sum(2)
        lp=(lpv+torch.logsumexp(clp,axis=1)-np.log(len(self.logq))).clamp(max=-1.e-6)
        joint=lp-torch.log(-torch.expm1(lp))
        adj=joint+u[:,20]
        direct=u[:,21]
        score=.14*direct+.48*adj+.38*joint
        return score,(v,sv,mu,sigma,rho,logweight,passV,joint,adj,direct,u[:,24:39])

@torch.inference_mode()
def latent(view,fold,name):
    x,b,_=view
    with np.load(FOLDER/'states'/f'{name}_{fold}.npz',allow_pickle=False) as d:
        x,b=transform(x,b,d['mapping'],d['alpha'])
        f=torch.from_numpy(np.clip((x-d['mu'])/d['sd'],-5,5).astype(np.float32))
        a=torch.from_numpy(b.astype(np.float32));net=Mixture(x.shape[1],False,name).eval()
        weights={k:torch.from_numpy(d[k]) for k in net.state_dict()}
    scores=[]
    for j in range(9):
        net.load_state_dict({k:v[j] for k,v in weights.items()})
        scores.append(net(f,a)[0].numpy().astype(float))
    return np.stack(scores).reshape(3,3,len(x)).mean(1).mean(0)
def forest(coords,fold):
    x,b=design(coords)
    a=np.column_stack([x,b[:,:2]])
    if not np.all(np.isfinite(a)):raise ValueError("Nonfinite trajectory features")
    with np.load(FOLDER/'states'/f'NaturalHGB_{fold}.npz',allow_pickle=False) as d:
        nodes=d['nodes'];initial=float(d['initial'])
    n,m=len(coords),len(nodes)
    # Simultaneously descend m trees for all n trajectories.
    ptr=np.zeros((n,m),dtype=int)
    ti=np.arange(m);ii=np.arange(n)[:,None]
    for _ in range(nodes.shape[1]+1):
        feature,c,left,right,leaf,value=np.moveaxis(nodes[ti,ptr],-1,0)
        if leaf.all():return initial+value.sum(axis=1)
        select=a[ii,feature.astype(int)]<=c
        ptr=np.where(leaf,ptr,np.where(select,left,right)).astype(int)
    raise RuntimeError('Invalid tree')
class Predictor:
    """Batch observation. q10 learned from training positives at 61. Supply the held-out study fold."""
    def __init__(self,model='LatentTree',fold=None):
        if model not in ('LatentTree','MixRev','L4Mirror','L4Mix') or fold not in range(5):raise ValueError('Unknown model or fold')
        self.model,self.fold=model,fold
        with np.load(FOLDER/f'{model}_{fold}.npz',allow_pickle=False) as d:
            self.cut=float(d['cut']);self.stop=float(d['stop']);self.head={w:d[f'head{w}'] for w in WINDOWS};self.terms=d['terms'].tolist()
            self.cfg=dict(strategy='PathFlat',mode='ridge',base={},predict={},library=[])
            self.distill=dict(name='current_distill_medium',coeff={w:d[f'd{w}'] for w in [31,46,61]})
            for w in WINDOWS:
                if w<91:self.cfg['base'][w]={k:d[f'{k}{w}'] for k in ['ap','auc','p91']}
                self.cfg['predict'][w]=d[f'h{w}']
                if w<76:self.cfg['library'].append((d[f's{w}'],d[f'lib{w}']))
    def score(self,coords):
        p=np.ascontiguousarray(coords,dtype=np.float64)
        if p.ndim!=3 or not len(p) or p.shape[2]!=2 or not np.isfinite(p).all():raise ValueError('Expected finite N x T x 2')
        w=p.shape[1]
        if w not in self.head:raise ValueError('Expected T in 31,46,61,76,91')
        z=observe(p)
        weights=self.head[w]
        x=np.column_stack([forest(p,self.fold) if k=='NaturalHGB' else latent(z,self.fold,k) for k in self.terms])
        return expit(x@weights[:-1]+weights[-1])
    def run(self,n,request,policy='PathFlat'):
        """request(id, cols) reads just the NEW columns, preserving order."""
        if not isinstance(n,(int,np.integer)) or n<1:raise ValueError('A nonempty batch is required')
        seen=np.zeros(n,dtype=int);buffer=np.empty((n,91,2),dtype=float)
        def read(w,ix):
            begin=int(seen[ix[0]])
            if not np.all(seen[ix]==begin) or begin>=w:raise ValueError('Illegal request')
            cols=np.arange(begin,w)
            new=np.asarray(request(ix.copy(),cols))
            if new.shape!=(len(ix),len(cols),2):raise ValueError('Unexpected shape')
            buffer[ix,begin:w]=new;seen[ix]=w
            return self.score(buffer[ix,:w])
        if policy=='PathFlat':L,q=policy4.replay(n,read,self.cfg)
        elif policy=='distill':L,q=replay(n,read,self.distill)
        elif policy=='early':
            q=read(31,np.arange(n))
            ix=np.flatnonzero(q>=self.stop)
            L=np.full(n,31)
            if len(ix):q[ix]=read(61,ix);L[ix]=61
        elif policy in ('fixed61','fixed91'):
            w=int(policy[5:]);L=np.full(n,w);q=read(w,np.arange(n))
        else:raise ValueError(policy)
        if not np.array_equal(L,seen):raise RuntimeError('Illegal prefix read')
        return q,q>=self.cut,L
    def predict(self,xy,policy='PathFlat'):
        a=np.asarray(xy)
        if a.ndim!=3 or a.shape[2]!=2 or a.shape[1]<(61 if policy in ('early','fixed61') else 91):raise ValueError('Insufficient trajectory points')
        return self.run(len(a),lambda ix,cols:a[np.ix_(ix,cols)],policy)
