"""Duration-stratified kinematic forecast, trained within four donor pigs for every fold."""
from features17 import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
SEEDS=(431,1687,3011)
class Horizon(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Dropout(.22),nn.Linear(96,48),nn.SiLU(),nn.Dropout(.12))
        self.mass=nn.Linear(48,3)
        self.head=nn.Sequential(nn.Linear(61,48),nn.SiLU(),nn.Linear(48,15))
    def forward(self,x,paths,hints):
        state=self.enc(x)
        h=self.head(torch.cat([state[:,None,:].expand(-1,3,-1),hints],2))
        mass=self.mass(state)
        v,a,p,base,arc,line,g,u=paths.unbind(2)
        V=v+(1.8*u+15*g)*h[:,:,0]
        A=a+(.11*u+.68*g)*h[:,:,1]
        P=p+(.65*u+13*g)*h[:,:,2]
        weights=h[:,:,3:6].softmax(2)
        R=base+arc*weights[:,:,1]+line*weights[:,:,2]+13*g*F.softplus(h[:,:,6]-1.)
        # Non-negative expected expansion. Rule SD for the binding velocity constraint
        # is estimated from velocity and its active competing lower bound.
        mu=torch.stack([V,A,P,R],2)
        units=torch.stack([3.1*u+15*g,.13*u+.65*g,.65*u+14*g,.55*u+11*g],2)
        sig=units*(.17+F.softplus(h[:,:,7:11]-.6))
        sv,sa,sp,sr=sig.unbind(2)
        bounds=torch.stack([torch.full_like(V,97.),R/.32,P/.71],2)
        b,j=bounds.max(2)
        noise=torch.stack([sv*0,sr/.32,sp/.71],2).gather(2,j[:,:,None]).squeeze(2)
        t=(V-b)/(sv**2+noise**2).sqrt()
        lateral=(A-3.5)/sa
        lin=(.32*V-R)/((.32*sv)**2+sr**2).sqrt()
        wob=(.71*V-P)/((.71*sv)**2+sp**2).sqrt()
        margins=torch.stack([(V-97)/sv,lateral,lin,wob],2)
        logpair=F.logsigmoid(torch.stack([t,lateral],2))
        logjoint=logpair.sum(2)-torch.sigmoid(h[:,:,11])*logpair.max(2).values
        # Secondary rule(s) carry uncertainty if two bounds nearly tie.
        z=logjoint-torch.log(-torch.expm1(logjoint.clamp(max=-1.e-6)))+.6*h[:,:,12]
        free=h[:,:,13]*2.-1.5
        return mass,z,free,margins,mu,sig,units
def fit(x,path,hints,bins,truth):
    mu=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.001).astype('f')
    avail=[torch.from_numpy(t) for t in [((x-mu)/sd).clip(-5,5),path,hints,bins.astype('int64'),truth]]
    weights={}
    for seed in SEEDS:
        torch.manual_seed(seed);model=Horizon(len(mu));opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.04)
        for epoch in range(1,15):
            if epoch==11:opt.param_groups[0]['lr']=.0008
            for ii in torch.randperm(len(x)).split(800):
                X,A,H,D,T=[v[ii] for v in avail]
                mass,z,free,margin,mean,sig,unit=model(X,A,H)
                rows=torch.arange(len(X));take=lambda a:a[rows,D]
                err=(T[:,:4]-take(mean))/take(sig)
                nll=(2*F.softplus(err)-err+torch.log(take(sig)/take(unit))).mean()
                rule=F.binary_cross_entropy_with_logits(take(margin),T[:,4:8])
                joint=F.binary_cross_entropy_with_logits(take(z),T[:,8])
                direct=F.binary_cross_entropy_with_logits(take(free),T[:,8])
                pred=(z.sigmoid()*mass.softmax(1)).sum(1)
                marginal=F.binary_cross_entropy(pred.clamp(1e-7,1-1e-7),T[:,8])
                loss=joint+.4*rule+.35*nll+.55*marginal+.25*direct+.25*F.cross_entropy(mass,D)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if epoch in (9,14):
                for key,a in model.state_dict().items():weights.setdefault(key,[]).append(a.detach().numpy().copy())
    return dict(center=mu,scale=sd,**weights)
class Future17:
    def __init__(self,i):
        with np.load(WGT/f'future{i}.npz') as f:self.m=dict(f)
        assert int(self.m['fold'])==i
        self.nets=[]
        for j in range(len(self.m['mass.bias'])):
            model=Horizon(len(self.m['center']))
            model.load_state_dict({k:torch.from_numpy(self.m[k][j]) for k in model.state_dict()})
            self.nets.append(model.eval())
        self.cal=cal16(i)
    @torch.inference_mode()
    def infer(self,x,paths,hints):
        X=torch.from_numpy(((x-self.m['center'])/self.m['scale']).clip(-5,5))
        args=[X,torch.from_numpy(paths),torch.from_numpy(hints)];out=[]
        for net in self.nets:
            d,z,b,m,*_=net(*args)
            mass=d.softmax(1);q=z.sigmoid()
            avg=lambda t:(t*mass).sum(1)
            out.append(torch.column_stack([avg(q),avg(b.sigmoid()),q,mass,avg(m[:,:,2].sigmoid()),avg(m[:,:,0].sigmoid()),avg(m[:,:,1].sigmoid())]))
        return torch.stack(out).mean(0).numpy()
    def predict(self,xy,stop):
        peer=field31(xy[:,:31]);out=np.zeros((len(xy),11))
        for w in W:
            i=np.flatnonzero(stop==w)
            if not len(i):continue
            v=xy[i,:w];q,k=xyz(v)
            out[i]=self.infer(*encode(q,k,pixel(v),history(v,peer[i]),stop[i],self.cal))
        return out
def train():
    start=perf_counter();r=roster();ref=study(r)
    with np.load(CACHE17/'prefix17.npz') as f:
        np.testing.assert_array_equal(r.row,f['row'])
        ix,w,q,k,px,h=[f[n] for n in ['ix','w','q','k','px','h']]
    w=w.astype(int)
    v,a,p,s=ref[['VCL','ALH','VAP','VSL']].values.T
    truth=np.column_stack([v,a,p,s,v>97,a>3.5,.32*v>s,.71*v>p,r.y.values]).astype('f')
    np.testing.assert_array_equal(truth[:,4:8].all(1),r.y)
    n=r.length.values[ix];bins=np.where(n>=119,2,np.where(n-w<15,0,1))
    valid=(n<=119)&r.valid.values[ix];pred=np.full((5,len(r),11),np.nan,dtype='f');logs=[]
    for i,animal in enumerate(BOARS):
        test=r.ID1.values[ix]==animal;train=valid&~test
        assert animal not in set(r.ID1.values[ix[train]])
        def at(mask):return encode(q[mask],k[mask],px[mask],h[mask],w[mask],cal16(i))
        members=fit(*at(train),bins[train],truth[ix[train]])
        np.savez(WGT/f'future{i}.npz',fold=i,**members)
        model=Future17(i)
        for ids in np.array_split(np.flatnonzero(test),10):
            pred[(w[ids]-31)//15,ix[ids]]=model.infer(*at(ids))
        logs.append(dict(held=animal,donors=','.join(sorted(set(r.ID1.values[ix[train]]))),rows=np.unique(ix[train]).size,
                  train_windows=train.sum(),test_windows=test.sum()))
        print(animal,round(perf_counter()-start,1),flush=True)
    np.testing.assert_array_equal(np.isfinite(pred).all(2),np.asarray(W)[:,None]<=r.length.values)
    np.savez(CACHE17/'future.npz',row=r.row,prob=pred)
    export17(pd.DataFrame(logs),'前缀网络训练划分.csv')
if __name__=='__main__':train()