"""Horizon-marginalized network. Every fit omits an entire animal, including calibration."""
from geometry import *
from time import perf_counter
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
SEEDS=(833,1607,2311)
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(n,80),nn.SiLU(),nn.Dropout(.16),
              nn.Linear(80,48),nn.SiLU(),nn.Dropout(.09),nn.Linear(48,11))
    def forward(self,x,aux):
        u=self.hidden(x)
        v,a,p,peak,arc,f,g,unit=aux.unbind(1)
        # Interpolate between the observed peak and a conditional future expansion.
        v=v+(1.9*unit+19*f)*u[:,0]
        a=a+(.085*unit+.9*g)*u[:,1]
        p=p+(.3*unit+19*g)*u[:,2]
        radius=peak+torch.sigmoid(u[:,3])*(arc-peak)+g*17*F.softplus(u[:,4]-.45)
        scale=torch.stack([3.3*unit+19*f,.15*unit+.88*g,1.4*unit+15*g,2.5*unit+16*g],1)
        mean=torch.stack([v-97,a-3.5,.32*v-radius,.71*v-p],1)
        std=scale*(.10+F.softplus(u[:,5:9]-.55))
        z=mean/std
        logp=F.logsigmoid(z)
        # Smooth interpolation of product and nested probabilities for correlated rules.
        joint=(logp.sum(1)-torch.sigmoid(u[:,9])*logp[:,:2].max(1).values).clamp(max=-1e-6)
        logits=joint-torch.log(-torch.expm1(joint))+.55*u[:,10]
        return logits,z,mean,std,scale
def loss(net,x,b,y,weight):
    val,z,mu,sd,unit=net(x,b)
    truth=y[:,:4]
    delta=(truth-mu)/sd
    continuous=(2*F.softplus(delta)-delta+torch.log(sd/unit)).mean(1)
    single=F.binary_cross_entropy_with_logits(z,(truth>0).float(),reduction='none').mean(1)
    joint=F.binary_cross_entropy_with_logits(val,y[:,4],reduction='none')
    return ((joint+.46*single+.23*continuous)*weight).mean()
def fit(x,aux,y,wt):
    mean=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.001).astype('f')
    tx=torch.from_numpy(np.clip((x-mean)/sd,-5,5));ta=torch.from_numpy(aux)
    ty=torch.from_numpy(y);tw=torch.from_numpy(wt)
    weights={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Net(x.shape[1])
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.035)
        for epoch in range(1,12):
            if epoch==8:opt.param_groups[0]['lr']=.001
            net.train()
            for ix in torch.randperm(len(tx)).split(1024):
                val=loss(net,tx[ix],ta[ix],ty[ix],tw[ix])
                opt.zero_grad(set_to_none=True);val.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step()
            if epoch in (7,11):
                for name,z in net.state_dict().items():weights.setdefault(name,[]).append(z.detach().numpy().copy())
    return dict(mean=mean,stdev=sd,**weights)
class Expert:
    def __init__(self,fold):
        with np.load(MODEL/f'elapsed_{fold}.npz') as f:self.m=dict(f)
        assert int(self.m['fold'])==fold
        self.nets=[]
        for i in range(2*len(SEEDS)):
            net=Net(len(self.m['mean']))
            net.load_state_dict({k:torch.from_numpy(self.m[k][i]) for k in net.state_dict()})
            self.nets.append(net.eval())
    @torch.inference_mode()
    def prob(self,q,k,w,h):
        x,a=design(q,k,w,h,self.m)
        x=torch.from_numpy(np.clip((x-self.m['mean'])/self.m['stdev'],-5,5));aux=torch.from_numpy(a)
        p=np.mean([torch.sigmoid(net(x,aux)[0]).numpy() for net in self.nets],axis=0)
        return np.clip(p,1.e-7,1-1.e-7)
    def infer(self,q,k,w):
        n=len(q);size=np.full(n,w)
        # Only a completed window and a candidate horizon enter this routine.
        long=self.prob(q,k,size,119)
        short=np.mean([self.prob(q,k,size,w+dt) for dt in (1,4,7,10,13)],axis=0)
        mix=np.zeros(n)
        # Train-side integration over possible natural endpoints in 15-point bins.
        for j,prior in enumerate(self.m['dist'][W.index(w)]):
            if prior>0:
                h=31+j*15+7
                v=long if h>=119 else short if h==w+7 else self.prob(q,k,size,h)
                mix+=prior*v
        return np.column_stack([short,long,mix])
def distribution(n,tr):
    # 119-point recordings form an atom at the nominal end, not a mid-bin event.
    slot=np.where(n==119,6,(n-31)//15)
    dist=np.array([np.bincount(slot[tr&(n>=size)],minlength=7) for size in W],float)
    return dist/dist.sum(axis=1,keepdims=True)
def train():
    start=perf_counter()
    r=roster();a=dataset(r);idx,w,q,k,valid=[a[x] for x in ['idx','w','q','k','usable']]
    n=r.length.to_numpy()
    v,al,p,s=a['target'].T
    y=np.column_stack([v-97,al-3.5,.32*v-s,.71*v-p,r.y]).astype('f')
    scores=np.full((5,len(r),3),np.nan)
    records=[]
    for i,animal in enumerate(BOARS):
        tr=(r.ID1.values!=animal)&valid
        end=a['ends'];end=end[tr[idx[end]]]
        assert not (r.ID1.values[idx[end]]==animal).any()
        cal=calibrate(q[end],a['target'][idx[end],:3])
        ii=np.flatnonzero(tr[idx]);assert np.all(r.ID1.values[idx[ii]]!=animal)
        x,aux=design(q[ii],k[ii],w[ii],n[idx[ii]],cal)
        wt=np.where(np.isin(w[ii],W),1.,.40).astype('f')
        wt[w[ii]==n[idx[ii]]]*=.5
        fitted=fit(x,aux,y[idx[ii]],wt)
        del x,aux
        dist=distribution(n,tr)
        np.savez_compressed(MODEL/f'elapsed_{i}.npz',**cal,**fitted,fold=i,dist=dist)
        model=Expert(i)
        for j,size in enumerate(W):
            choose=np.flatnonzero((w==size)&(r.ID1.values[idx]==animal))
            for ix in np.array_split(choose,1+len(choose)//1536):
                scores[j,idx[ix]]=model.infer(q[ix],k[ix],size)
        records.append(dict(held=animal,donors=','.join(np.unique(r.ID1.values[tr])),n_tracks=tr.sum(),windows=len(ii),calibration=len(end)))
        print(animal,len(ii),round(perf_counter()-start,2),flush=True)
    assert np.array_equal(np.isfinite(scores).all(axis=2),np.array(W)[:,None]<=n[None,:])
    np.savez_compressed(CACHE/'elapsed.npz',row=r.row,score=scores)
    write(pd.DataFrame(records),'网络训练划分.csv')
if __name__=='__main__':train()
