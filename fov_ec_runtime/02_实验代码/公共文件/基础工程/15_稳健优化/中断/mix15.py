"""Latent-duration expert with two radial modes and a displacement-denoising prior."""
from pixel import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
def values(q,k,w,ext,rad,px,c):
    velocities=apply_pixel(q,px,c)
    clean=q.copy();clean[:,:3]=velocities
    empty=dict(mu=np.zeros(q.shape[1]),sd=np.ones(q.shape[1]),weight=np.zeros((q.shape[1]+1,3)))
    x,aux=design(clean,k,w,ext,rad,empty)
    return np.column_stack([x,velocities-q[:,:3],px[:,0:45:3]]).astype('f'),aux
class Mixture(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(n,72),nn.SiLU(),nn.Dropout(.18),
                        nn.Linear(72,48),nn.SiLU(),nn.Dropout(.15),nn.Linear(48,30))
        self.register_buffer('time',torch.arange(15,dtype=torch.float32)[None,:])
    def forward(self,x,aux,rad):
        z=self.core(x)
        v,a,p,peak,d,g=[y[:,None] for y in aux.unbind(1)]
        u=[f[:,None] for f in z.T]
        dt=self.time;w=dt/(dt+d);r=w.sqrt()
        # Both modes' maxima exceed or equal the observed maximum.
        base=(rad*torch.softmax(z[:,6:11],dim=1)[:,None,:]).sum(2)
        stable=peak+F.softplus(u[11]-3.)*dt+base*torch.sigmoid(u[12]-1.5)
        moving=peak+base*(.5+torch.sigmoid(u[13]))+dt*F.softplus(u[14]-2.)
        c=v+3.4*g*u[0]+20*w*u[1]
        a=a+.17*g*u[2]+1.05*w*u[3]
        p=p+.33*g*u[4]+18*w*u[5]
        mu=torch.stack([c-97,a-3.5,.71*c-p],2)
        scale=torch.stack([3.9*g+14*w,.17*g+.85*w,2.8*g+13*w],2)
        sd=scale*(.11+F.softplus(z[:,15:18][:,None,:]-.55))
        left=.32*c-76.8*stable/(dt+d)
        right=.32*c-76.8*moving/(dt+d)
        beta1=(1.12*g+6*w)*(.12+F.softplus(u[18]-.55))
        beta2=(1.12*g+15*w)*(.10+F.softplus(u[19]-.55))
        mix=u[20]+r*u[21]
        l1=F.logsigmoid(mix);l2=F.logsigmoid(-mix)
        loglin=torch.logaddexp(l1+F.logsigmoid(left/beta1),l2+F.logsigmoid(right/beta2))
        L=mu/sd;ll=F.logsigmoid(L)
        joint=(ll.sum(2)-torch.sigmoid(u[22])*torch.maximum(ll[:,:,0],ll[:,:,1])+loglin).clamp(max=-1.e-6)
        logits=joint-torch.log(-torch.expm1(joint))+.50*u[23]+.5*r*u[24]
        t=(dt-7)/7
        logduration=u[25]*t+u[26]*(t*t-.38)+u[27]*(dt==0)+u[28]*(dt==14)+u[29]*(t**3-.6*t)
        return logits,logduration,L,mu,sd,scale,loglin,l1,l2,left,right,beta1,beta2
def loss(model,x,aux,rad,y,dt,weights):
    logits,h,L,mu,sd,scale,ll,l1,l2,left,right,b1,b2=model(x,aux,rad)
    j=torch.arange(len(x));truth=y[:,[0,1,3]];label=y[:,4]
    prob=(torch.sigmoid(logits)*torch.softmax(h,1)).sum(1)
    conditional=F.binary_cross_entropy_with_logits(logits[j,dt],label,reduction='none')
    direct=F.binary_cross_entropy(prob.clamp(1e-7,1-1e-7),label,reduction='none')
    single=F.binary_cross_entropy_with_logits(L[j,dt],(truth>0).float(),reduction='none').sum(1)
    lin=ll[j,dt].clamp(max=-1.e-6)
    single-=torch.where(y[:,2]>0,lin,torch.log(-torch.expm1(lin)))
    delta=(truth-mu[j,dt])/sd[j,dt]
    continuous=(2*F.softplus(delta)-delta+torch.log(sd[j,dt]/scale[j,dt])).sum(1)
    def ll_rad(p,m,s):
        q=(y[:,2]-m[j,dt])/s[j,dt]
        return p[j,dt]+q-2*F.softplus(q)-torch.log(s[j,dt])
    continuous-=torch.logaddexp(ll_rad(l1,left,b1),ll_rad(l2,right,b2))
    hazard=F.cross_entropy(h,dt,reduction='none')
    return (weights[:,0]*(conditional+.18*single+.095*continuous)+weights[:,1]*(.75*direct+.08*hazard)).mean()
def fit(x,aux,rad,truth,dt,weight,seeds):
    mean=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.001).astype('f')
    x=torch.from_numpy(np.clip((x-mean)/sd,-5,5));a=torch.from_numpy(aux)
    rad=torch.from_numpy(rad);y=torch.from_numpy(truth)
    dt=torch.from_numpy(dt).long();weight=torch.from_numpy(weight)
    bank={}
    for seed in seeds:
        torch.manual_seed(seed)
        model=Mixture(x.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.04)
        for epoch in range(1,12):
            if epoch==8:opt.param_groups[0]['lr']=.001
            model.train()
            for ix in torch.randperm(len(x)).split(1024):
                v=loss(model,x[ix],a[ix],rad[ix],y[ix],dt[ix],weight[ix])
                opt.zero_grad(set_to_none=True);v.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
            if epoch in (7,11):
                for k,v in model.state_dict().items():bank.setdefault(k,[]).append(v.detach().numpy().copy())
    return dict(mean=mean,stdev=sd,**bank)
class Model:
    def __init__(self,source):
        self.m=source
        self.nets=[]
        for i in range(len(source['time'])):
            net=Mixture(len(source['mean']))
            net.load_state_dict({k:torch.from_numpy(source[k][i]) for k in net.state_dict()})
            self.nets.append(net.eval())
    @torch.inference_mode()
    def predict(self,q,k,w,ext,rad,px):
        x,aux=values(q,k,w,ext,rad,px,self.m)
        tx=torch.from_numpy(np.clip((x-self.m['mean'])/self.m['stdev'],-5,5))
        ta=torch.from_numpy(aux);tr=torch.from_numpy(rad)
        out=[]
        for model in self.nets:
            logits,h,*_=model(tx,ta,tr)
            b=torch.sigmoid(logits)
            out.append(torch.stack([(b*torch.softmax(h,1)).sum(1),b.std(1),b[:,:5].mean(1),b[:,10:].mean(1)],1).numpy())
        return np.mean(out,axis=0).clip(1.e-7,1.-1.e-7)
def train(seeds=(6851,1733,3299)):
    import time,pandas as pd
    from frozen import roster,BOARS
    t0=time.time();r=roster();n=r.length.values
    a=np.load(LEG/'training.npz');orig=np.load(P15/'pixel.npz');px,ends=orig['px'],orig['ends']
    row=a['idx'];w=a['w'];q=a['q'];k=a['k'];rad=a['rad'];ext=a['ext']
    v,b,p,s=a['truth'].T;truth=np.column_stack([v-97,b-3.5,.32*v-s,.71*v-p,r.y.values]).astype('f')
    valid=r.valid.values&(n<=119);dt=n[row]-w
    nat=np.isin(w,SW)
    prob=np.full((4,len(r),4),np.nan)
    logs=[]
    for i,boar in enumerate(BOARS):
        tr=(r.ID1.values!=boar)&valid
        train=np.flatnonzero((dt>=0)&(dt<=14)&tr[row]&(nat|(dt>0)))
        assert not (r.ID1.values[row[train]]==boar).any()
        mask=tr[a['ei']]
        cal=fit_pixel(a['eq'][mask],ends[mask],a['truth'][a['ei'][mask],:3])
        x,aux=values(q[train],k[train],w[train],ext[train],rad[train],px[train],cal)
        low=np.where(w[train]>76,.25,.6)
        wt=np.column_stack([np.where(nat[train],1.,low),np.where(nat[train],1.,0.)]).astype('f')
        bank=fit(x,aux,rad[train],truth[row[train]],dt[train],wt,seeds)
        path=P15/f'mix_{i}.npz';np.savez_compressed(path,fold=i,**cal,**bank)
        with np.load(path) as f:net=Model(dict(f))
        for j,size in enumerate(SW):
            ids=np.flatnonzero((w==size)&(r.ID1.values[row]==boar))
            for ix in np.array_split(ids,1+len(ids)//768):
                prob[j,row[ix]]=net.predict(q[ix],k[ix],w[ix],ext[ix],rad[ix],px[ix])
        print(boar,len(train),round(time.time()-t0,1),flush=True)
        logs.append(dict(held=boar,donors=' '.join(np.unique(r.ID1.values[tr])),n_samples=len(train),
                        n_natural=int(nat[train].sum()),n_calibrate=int(mask.sum())))
        np.savez_compressed(P15/'scores.npz',row=r.row.values,prob=prob)
    assert np.array_equal(np.isfinite(prob).all(2),np.array(SW)[:,None]<=n)
    pd.DataFrame(logs).to_csv(P15/'训练折.csv',encoding='utf-8-sig',index=False)
if __name__=='__main__':train()