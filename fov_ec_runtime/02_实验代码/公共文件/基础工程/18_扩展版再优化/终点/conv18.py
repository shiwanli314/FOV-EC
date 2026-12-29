"""Local displacement calibration with masked three-step convolutions and a constrained kinematic likelihood."""
from pathlib import Path
import os,sys,time
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[1]
R17=ROOT/'17_扩展版深度优化'
DATA=R17/'终点'
def inputs(x,n):
    n=np.asarray(n).astype(int)
    cl=np.minimum(np.arange(119)[None,:],n[:,None]-1)
    # Index only received coordinates, even for padded input arrays.
    xy=x[np.arange(len(n))[:,None],cl].astype('f')
    assert np.isfinite(xy).all() and np.all((31<=n)&(n<=119))
    z=xy[:,:,0]+1j*xy[:,:,1]
    d=np.diff(z,axis=1)
    t=np.arange(118)[None,:]
    ok=t<n[:,None]-1
    u=np.pad((z[:,12:]-z[:,2:-10])/10.,((0,0),(11,0)))*ok
    ah=ok&(t>=11)
    h=d.real*(1.+1j)+u
    v=76.8*abs(d).sum(1)/(n-1)
    a=2.56*(abs(h)*ah).sum(1)/(n-12)
    p=76.8*abs(u).sum(1)/(n-12)
    s=76.8*abs((u*(t>11)).cumsum(1)).max(1)/(n-12)
    l=np.pad(d[:,:-1],((0,0),(1,0)))
    r=np.pad(d[:,1:],((0,0),(0,1)))
    def project(other,ref):return (other*ref.conj()).real/(abs(ref)+.15)
    # Sign-invariant and angle-aware displacement features.
    f=[abs(d),abs(d.real),abs(d.imag),abs(d)==0,abs(d)<1.1,abs(d)<1.5,
       abs(l+r),abs(l-r),abs(l+d),abs(d+r),abs(2*d-l-r)*.5,project(l,d),project(r,d),
       np.sign(d.real)*l.real,np.sign(d.real)*r.real,abs(l.real+r.real),abs(u),abs(h),
       abs(u.real),abs(u.imag),project(d,u),project(h,u),
       np.sign(d.real)*u.real,np.sign(d.real)*u.imag]
    for step in (2,4):
        end=np.minimum(t+step+1,n[:,None]-1);start=np.maximum(t-step,0)
        w=(np.take_along_axis(z,end,1)-z[:,start[0]])/np.maximum(end-start,1)
        f.extend([abs(w),project(w,d),np.sign(d.real)*w.real,abs(w.real)])
    feature=np.stack(f,2).clip(-4,5).astype('f')
    feature=(feature-.65)*.7
    feature*=ok[:,:,None]
    return feature.astype('f2'),np.column_stack([v,a,p,s]).astype('f')
class KinematicConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(32,16)
        self.conv=nn.Linear(48,16)
        self.moving=nn.Linear(16,4)
        self.bias=nn.Sequential(nn.Linear(42,24),nn.SiLU(),nn.Linear(24,10))
    def forward(self,x,b,n):
        t=torch.arange(x.shape[1])[None,:]
        valid=t<n[:,None]-1
        smooth=valid&(t>=11)
        h=F.silu(self.embed(x))*valid.unsqueeze(-1)
        h=F.pad(h,(0,0,1,1))
        v=F.silu(self.conv(h.unfold(1,3,1).reshape(x.shape[0],x.shape[1],48)))
        allavg=(v*valid.unsqueeze(-1)).sum(1)/(n[:,None]-1.)
        smoothavg=(v*smooth.unsqueeze(-1)).sum(1)/(n[:,None]-12.)
        # Two local moments isolate x-only lateral movement and unsmoothed total travel.
        em=self.moving(torch.stack([allavg,smoothavg],1))
        motion=torch.stack([em[:,0,0],em[:,1,1],em[:,1,2],em[:,1,3]],1)
        init=x[:,0,:3]
        tail=x[torch.arange(len(x)),n.long()-2,:2]
        inp=torch.cat([allavg*3.,smoothavg*3.,b/torch.tensor([115.,4.,55.,40.])-1.,n[:,None]/60.-1.,init,tail],1)
        y=self.bias(inp)
        unit=torch.tensor([4.7,.20,.37,.31])
        mu=b+torch.tensor([-5.,-.15,-.15,0.])+unit*(motion*1.75+.6*y[:,:4])
        sd=unit*(50./n[:,None]).sqrt()*(.20+F.softplus(y[:,4:8]))
        v,a,p,s=mu.unbind(1);sv,sa,sp,ss=sd.unbind(1)
        bounds=torch.stack([v-97,v-p/.71,v-s/.32],1)
        widths=torch.stack([sv,(sv**2+(sp/.71)**2).sqrt(),(sv**2+(ss/.32)**2).sqrt()],1)
        vel=(bounds/widths).amin(1)
        alh=(a-3.5)/sa
        # Correlated lower tails: between independent and perfectly concordant cut events.
        scores=torch.stack([vel,alh],1)
        logp=F.logsigmoid(1.66*scores)
        logjoint=logp.sum(1)-y[:,8].sigmoid()*logp.amax(1)
        out=logjoint-torch.log(-torch.expm1(logjoint.clamp(max=-1e-6)))+.25*y[:,9]
        return out,mu,sd,scores
def fit(x,b,n,Y,train,test,seed,ep):
    torch.manual_seed(seed)
    model=KinematicConv()
    params=list(model.parameters())
    m=[torch.zeros_like(v) for v in params]
    r=[torch.zeros_like(v) for v in params]
    it=0
    trx=train[n[train]<=61];try2=train[n[train]>61]
    for e in range(ep):
        lr=.005 if e<ep*.65 else .0015
        for g in (trx,try2):
            for idx in g[torch.randperm(len(g))].split(256):
                it+=1
                v,s=n[idx],Y[idx]
                y,mu,sd,sub=model(x[idx,:int(v.max())-1].float(),b[idx],v)
                res=(s[:,:4]-mu)/sd
                fit=(.5*res.square()+sd.log()).mean()
                cls=F.binary_cross_entropy_with_logits(y,s[:,4])
                tags=torch.stack([(s[:,0]>97)&(s[:,0]*.71>s[:,2])&(s[:,0]*.32>s[:,3]),s[:,1]>3.5],1)
                term=F.binary_cross_entropy_with_logits(sub*1.66,tags.float())
                loss=fit+(.05 if e<ep*.5 else .18)*(cls+.35*term)
                model.zero_grad(set_to_none=True)
                loss.backward()
                with torch.no_grad():
                    for p,a,c in zip(params,m,r):
                        a.lerp_(p.grad,.1);c.mul_(.99).addcmul_(p.grad,p.grad,value=.01)
                        p.mul_(1-lr*.01).addcdiv_(a,c.sqrt().add_(1.e-7),value=-lr*np.sqrt(1-.99**it)/(1-.9**it))
    model.eval()
    with torch.no_grad():pred=[torch.cat(q,0).numpy() for q in zip(*[model(x[ii].float(),b[ii],n[ii]) for ii in test.split(192)])]
    return {k:w.numpy() for k,w in model.state_dict().items()},pred
def train(seed=193,ep=17):
    st=time.time()
    with np.load(DATA/'seq.npz') as f:
        X=f['xy'];n=f['n']
    with np.load(DATA/'x.npz') as f:
        np.testing.assert_array_equal(f['n'],n)
        Y=np.column_stack([f['y'],f['truth']]).astype('f');a=f['animal'];valid=f['valid'];row=f['row']
    x=torch.empty((len(n),118,32),dtype=torch.float16);b=torch.empty((len(n),4))
    for j in np.array_split(np.arange(len(n)),56):
        s,t=inputs(X[j],n[j]);x[j]=torch.from_numpy(s);b[j]=torch.from_numpy(t)
    N=torch.from_numpy(n.astype('i4'));target=torch.from_numpy(Y)
    logp=np.full(len(n),np.nan);mu=np.full((len(n),4),np.nan);sd=mu.copy();sub=mu[:,:2].copy()
    print('ready',round(time.time()-st,1),flush=True)
    for i in range(5):
        tr=np.flatnonzero((a!=i)&valid)
        held=np.flatnonzero((a==i)&(n<91))
        assert i not in set(a[tr]) and len(set(a[tr]))==4
        weights,out=fit(x,b,N,target,torch.from_numpy(tr),torch.from_numpy(held),seed,ep)
        logp[held],mu[held],sd[held],sub[held]=out
        np.savez_compressed(DIR/f'conv_{seed}_{i}.npz',fold=i,train=np.unique(a[tr]),n_train=len(tr),**weights)
        ok=held[valid[held]]
        print(i,len(tr),round(time.time()-st,1),np.std(mu[ok]-Y[ok,:4],axis=0),flush=True)
    np.savez_compressed(DIR/f'conv_{seed}.npz',row=row,logit=logp,mu=mu,sd=sd,sub=sub)
if __name__=='__main__':train(*map(int,sys.argv[1:]))