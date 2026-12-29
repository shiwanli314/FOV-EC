"""Learn a shared local correction for the aggregation error in reported kinematics."""
from pathlib import Path
import os,sys,time
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from grid import DIR,ROOT,BOARS
torch.set_num_threads(1)
def make_input(x,n):
    w=x.shape[1]
    z=x[:,:,0].astype('f')+1j*x[:,:,1].astype('f')
    zi=np.minimum(np.arange(w)[None,:],n[:,None]-1)
    z=np.take_along_axis(z,zi,axis=1)
    d=np.diff(z,axis=1);l=np.pad(d[:,:-1],((0,0),(1,0)));r=np.pad(d[:,1:],((0,0),(0,1)))
    u=np.pad((z[:,12:]-z[:,2:-10])/10.,((0,0),(11,0)))
    h=d.real*(1+1j)+u
    t=np.arange(w-1)[None,:];ok=(t<n[:,None]-1);use=ok&(t>=11)
    def proj(v,a):
        return (v*a.conj()).real/(abs(a)+.1)
    a=[abs(d),abs(l),abs(r),abs(l+r),abs(d+l),abs(d+r),abs(r-l),abs(d-(l+r)/2),
       proj(l,d),proj(r,d),(abs(d)<.1),abs(d.real),abs(l.real),abs(r.real),abs(l.real+r.real),
       np.sign(d.real)*l.real,np.sign(d.real)*r.real,abs(u),abs(h),proj(u,h),np.sign(d.real)*u.real,np.sign(d.real)*u.imag,
       abs(u.real),abs(u.imag),proj(d,u),proj(l+r,u),np.abs(u.real+u.imag),np.broadcast_to((t==0)|(t==n[:,None]-2),d.shape)]
    feat=np.stack(a,axis=2).astype('f')
    feat=np.clip((feat-.5)*.6,-3,3)
    v=76.8*(abs(d)*ok).sum(1)/(n-1);al=2.56*(abs(h)*use).sum(1)/(n-12)
    vp=76.8*(abs(u)*use).sum(1)/(n-12);vs=76.8*np.abs((u*use*(t>11)).cumsum(1)).max(1)/(n-12)
    return feat,np.column_stack([v,al,vp,vs]).astype('f')
def generate():
    import pandas as pd
    r=pd.read_csv(ROOT/'00_论文正式版/结果/逐轨判读.csv.gz')
    df=pd.read_csv(ROOT/'03_实验结果/明细/linkage/linkage.csv')
    at=(df.n.cumsum()-df.n).values[r.row.values-1]
    raw=pd.read_csv(ROOT/'02_原始数据/Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
    n=np.minimum(r.length.values,119)
    x=raw[at[:,None]+np.minimum(np.arange(119)[None,:],n[:,None]-1)]
    del raw
    np.savez(DIR/'seq.npz',xy=x.astype('i2'),n=n)
class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(28,16),nn.SiLU(),nn.Linear(16,16),nn.SiLU())
        self.param=nn.Sequential(nn.Linear(40,32),nn.SiLU(),nn.Linear(32,10))
    def forward(self,feat,base,n):
        t=torch.arange(feat.size(1))[None,:]
        v=self.layers(feat)
        valid=(t<n[:,None]-1)
        ah=valid&(t>=11)
        m=(v*valid.unsqueeze(2)).sum(1)/(n[:,None]-1.)
        h=(v*ah.unsqueeze(2)).sum(1)/(n[:,None]-12.)
        gl=torch.cat([m*5.,h*5.,base/torch.tensor([120.,4.,50.,40.])-1.,n[:,None]/60.,60./n[:,None],feat[:,0,:2]],1)
        p=self.param(gl)
        scale=(50./n[:,None])**.5
        target=base+torch.tensor([-5.,-.15,-.16,0.])+p[:,:4]*torch.tensor([5.,.2,.35,.3])
        sd=scale*torch.tensor([4.6,.19,.39,.30])*(.25+F.softplus(p[:,4:8]))
        v,a,b,s=target.unbind(1);vv,aa,bb,ss=sd.unbind(1)
        residual=torch.stack([(v-97.)/vv,(v-s/.32)/torch.sqrt(vv**2+(ss/.32)**2),
                              (v-b/.71)/torch.sqrt(vv**2+(bb/.71)**2)],1)
        vel=residual.amin(1)
        al=(a-3.5)/aa
        f=F.logsigmoid(1.7*torch.stack([vel,al],1))
        lp=f.sum(1)-f.amax(1)*p[:,8].sigmoid()
        score=lp-torch.log(-torch.expm1(lp.clamp(max=-1.e-6)))+.4*p[:,9]
        return target,sd,score
def train(x,b,n,Y,train,held,seed,epochs):
    torch.manual_seed(seed)
    model=Local()
    med=torch.tensor([4.6,.19,.39,.30])
    params=list(model.parameters())
    g1=[torch.zeros_like(v) for v in params];g2=[torch.zeros_like(v) for v in params]
    it=0
    for ep in range(epochs):
        model.train()
        lr=.006 if ep<epochs*.7 else .002
        for j in train[torch.randperm(len(train))].split(384):
            # Crop to the longest length in this minibatch.
            m,s,p=model(x[j].float(),b[j],n[j])
            res=(Y[j,:4]-m)/s
            obj=(.5*res.square()+(s/med).log()).mean(1)
            cls=F.binary_cross_entropy_with_logits(p,Y[j,4],reduction='none').clip(max=25.)
            w=.04 if ep<epochs*.5 else .15
            loss=(obj+w*cls).mean()
            model.zero_grad(set_to_none=True)
            loss.backward();it+=1
            with torch.no_grad():
                for q,mu,var in zip(params,g1,g2):
                    mu.lerp_(q.grad,.1);var.mul_(.99).addcmul_(q.grad,q.grad,value=.01)
                    q.mul_(1.-lr*.008).addcdiv_(mu,var.sqrt().add_(1e-7),value=-lr*np.sqrt(1-.99**it)/(1-.9**it))
    model.eval()
    with torch.no_grad():
        out=[model(x[j].float(),b[j],n[j]) for j in held.split(512)]
        pred=[torch.cat(z,0) for z in zip(*out)]
    return {k:v.numpy() for k,v in model.state_dict().items()},pred
def run(seed=121,n_ep=14):
    if not (DIR/'seq.npz').exists():generate()
    t=time.time()
    with np.load(DIR/'seq.npz') as f:X=f['xy'];n=f['n']
    with np.load(DIR/'x.npz') as f:
        a=f['animal'];y=np.column_stack([f['y'],f['truth']]).astype('f')
        good=f['valid'];row=f['row']
    x=torch.empty((len(n),118,28),dtype=torch.float16);b=torch.empty((len(n),4))
    for ii in np.array_split(np.arange(len(n)),52):
        q,u=make_input(X[ii],n[ii])
        x[ii]=torch.from_numpy(q.astype('f2'));b[ii]=torch.from_numpy(u)
    v=torch.from_numpy(n.astype('i4'));Y=torch.from_numpy(y)
    prob=np.full(len(n),np.nan);means=np.zeros((len(n),4));sds=np.zeros((len(n),4))
    print('ready',time.time()-t,flush=True)
    for i in range(5):
        tr=torch.from_numpy(np.flatnonzero((a!=i)&good));held=torch.from_numpy(np.flatnonzero((a==i)&(n<91)))
        state,pred=train(x,b,v,Y,tr,held,seed,n_ep)
        prob[held]=pred[2].sigmoid().numpy()
        means[held]=pred[0].numpy();sds[held]=pred[1].numpy()
        np.savez(DIR/f'micro_{seed}_{i}.npz',fold=i,**state)
        ok=good[held]
        print(i,round(time.time()-t,1), np.std((Y[held,:4]-pred[0]).numpy()[ok],axis=0),flush=True)
    np.savez_compressed(DIR/f'micro_{seed}.npz',prob=prob,mu=means,sd=sds,row=row)
if __name__=='__main__':run(*map(int,sys.argv[1:]))