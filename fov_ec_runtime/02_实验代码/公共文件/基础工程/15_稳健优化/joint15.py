"""Joint conditional estimates at possible endpoints. No target, time of loss or boar ID at inference."""
from common15 import *
from geometry import calibrate,design
from duration import vicinity,descriptors
from features14 import motion
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
SEEDS=(1609,3083,1297)
def local(q,k,xy,context):
    n=len(xy)
    x=descriptors(xy,context)
    extra,r=motion(xy)
    # Origin of the smoothed path is the first eligible smoothed position.
    return np.column_stack([x,extra,r[:,7,:],r[:,-1,:]]).astype('f')
def field31(x):
    # Covariates visible for every member enrolled at time 31.
    z=x[:,:,0].astype(float)+1j*x[:,:,1]
    d=np.diff(z,axis=1);s=abs(d)
    a=(z[:,12:]-z[:,2:-10])/10
    h=abs(d[:,11:].real*(1+1j)+a)
    path=abs(np.cumsum(a[:,1:],axis=1))
    val=np.column_stack([s.mean(1),abs(d.real).mean(1),s.std(1),(s==0).mean(1),
         abs(a).mean(1),path.max(1)/19,abs(z[:,-1]-z[:,0])/30,h.mean(1)])
    nf=len(x)
    # Include one's own movements in the population summaries, as at inference.
    av=val.mean(0);sd=val.std(0)
    return np.column_stack([vicinity(x),np.broadcast_to(av,val.shape),np.broadcast_to(sd,val.shape),
                      ((val-av)/(.07+sd)).clip(-3,3)])
def source():
    r=roster();z=load()
    with np.load(C14/'wave.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        ix,w,q,k=[f[x] for x in ['ix','w','q','k']]
    with np.load(CACHE/'geometry.npz') as f:
        np.testing.assert_array_equal(f['source'],r.row)
        e=f['ends'];eq=f['q'][e];ei=f['idx'][e];target=f['target']
    xy=z['xy'];del z
    context=np.empty((len(r),29))
    for g in r.groupby(['ID1','ID2']).indices.values():context[g]=field31(xy[g,:31])
    X=[]
    for size in W:
        ids=ix[w==size]
        for g in np.array_split(ids,1+len(ids)//750):X.append(local(None,None,xy[g,:size],context[g]))
    ext=np.vstack(X)
    return r,ix,w,q,k,ext,eq,ei,target
def build(q,k,w,local,cal):
    # The first slot is the bin containing the current checkpoint, next four bins are 15 apart.
    x,aux=design(q,k,w,119,cal)
    v,a,p=aux[:,:3].T;peak,end,omega,speed,forward,side=k[:,:6].T
    full=119
    time=np.column_stack([np.maximum(w,np.minimum(113,38+15*j)) for j in range(6)]+[np.full(len(q),full)])
    dt=time-w[:,None]
    f=dt/(time-1);g=dt/(time-12)
    u=np.sqrt(52./(w-10))
    rate=76.8/(time-12);current=peak[:,None]*rate
    psi=omega[:,None]*dt
    vel=(forward+1j*side)[:,None]*np.exp(3j*omega[:,None])
    arc=np.maximum(peak[:,None],abs(end[:,None]+vel*dt*np.exp(.5j*psi)*np.sinc(psi/(2*np.pi))))*rate
    line=np.maximum(peak[:,None],abs(end[:,None]+(forward+1j*side)[:,None]*dt))*rate
    units=np.broadcast_to(u[:,None],dt.shape)
    d=np.broadcast_to(w[:,None],dt.shape)
    vv,aa,pp=[np.broadcast_to(t[:,None],dt.shape) for t in (v,a,p)]
    paths=np.stack([vv,aa,pp,current,arc,line,f,g,units],axis=2)
    hints=np.stack([dt/90.,g,f,np.sqrt(g),time/119.,(time==119),d/119.,
        (.32*vv-current)/(1.4*units+12*g),(.32*vv-arc)/(1.4*units+12*g),
        (.32*vv-line)/(1.4*units+12*g),(vv-97)/(3.1*units+16*f),(aa-3.5)/(.14*units+.7*g),
        (.71*vv-pp)/(3*units+12*g)],axis=2)
    return np.column_stack([x,local]).astype('f'),paths.astype('f'),hints.clip(-4,4).astype('f')
class Joint(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Dropout(.19),nn.Linear(96,48),nn.SiLU(),nn.Dropout(.12))
        self.density=nn.Linear(48,7)
        self.end=nn.Sequential(nn.Linear(61,40),nn.SiLU(),nn.Linear(40,12))
    def forward(self,x,paths,hints,bin_id):
        hidden=self.state(x)
        mask=torch.arange(7)[None,:]<bin_id[:,None]
        mass=F.log_softmax(self.density(hidden).masked_fill(mask,-100.),1)
        out=self.end(torch.cat([hidden[:,None,:].expand(-1,7,-1),hints],2))
        v,a,p,cur,arc,line,f,g,u=paths.unbind(2)
        v=v+(2.4*u+16*f)*out[:,:,0]
        a=a+(.09*u+.8*g)*out[:,:,1]
        p=p+(.3*u+17*g)*out[:,:,2]
        weights=out[:,:,3:6].softmax(2)
        peak=cur+(arc-cur)*weights[:,:,1]+(line-cur)*weights[:,:,2]+g*15*F.softplus(out[:,:,6]-.6)
        avg=torch.stack([v-97,a-3.5,.32*v-peak,.71*v-p],2)
        unit=torch.stack([3.1*u+16*f,.14*u+.7*g,1.35*u+12*g,2.4*u+15*g],2)
        sd=unit*(.1+F.softplus(out[:,:,7:11]-.6))
        m=avg/sd;logp=F.logsigmoid(m)
        ll=logp.sum(2)-.55*logp[:,:,:2].max(2).values
        cls=ll-torch.log(-torch.expm1(ll.clamp(max=-1.e-6)))+.55*out[:,:,11]
        prob=torch.sigmoid(cls)
        return (prob*mass.exp()).sum(1),cls,mass,m,avg,sd,unit
def loss(model,X,A,H,W0,ends,y):
    prob,cls,mass,m,avg,sd,unit=model(X,A,H,W0)
    ids=torch.arange(len(X))
    def take(t):return t[ids,ends]
    t=y[:,:4]
    delta=(t-take(avg))/take(sd)
    nll=(2*F.softplus(delta)-delta+torch.log(take(sd)/take(unit))).mean(1)
    rule=F.binary_cross_entropy_with_logits(take(m),(t>0).float(),reduction='none').mean(1)
    joint=F.binary_cross_entropy_with_logits(take(cls),y[:,4],reduction='none')
    marginal=F.binary_cross_entropy(prob.clamp(1e-7,1.-1e-7),y[:,4],reduction='none')
    return (joint+.4*rule+.22*nll+.65*marginal-.13*take(mass)).mean()
def fit(x,a,h,w,ends,y,seed_list):
    mean=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.001).astype('f')
    args=[torch.from_numpy(t) for t in [((x-mean)/sd).clip(-5,5),a,h,w,ends,y]]
    bank=dict()
    for seed in seed_list:
        torch.manual_seed(seed);net=Joint(x.shape[1])
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
        for epoch in range(1,13):
            if epoch==8:opt.param_groups[0]['lr']=.001
            for ii in torch.randperm(len(x)).split(768):
                value=loss(net,*[v[ii] for v in args])
                opt.zero_grad(set_to_none=True);value.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step()
            if epoch in (8,12):
                for key,v in net.state_dict().items():bank.setdefault(key,[]).append(v.detach().numpy().copy())
    return dict(xmu=mean,xsd=sd,**bank)
class Expert15:
    def __init__(self,i):
        with np.load(M15/f'joint{i}.npz') as f:self.m=dict(f)
        assert int(self.m['fold'])==i
        self.nets=[]
        for j in range(len(self.m['density.weight'])):
            net=Joint(len(self.m['xmu']))
            net.load_state_dict({k:torch.from_numpy(self.m[k][j]) for k in net.state_dict()})
            self.nets.append(net.eval())
    @torch.inference_mode()
    def infer(self,q,k,w,ext):
        x,a,h=build(q,k,w,ext,self.m)
        xx=torch.from_numpy(((x-self.m['xmu'])/self.m['xsd']).clip(-5,5))
        bin_id=torch.LongTensor((w-31)//15);idx=torch.arange(len(q))
        out=[]
        for net in self.nets:
            p,c,g,*_=net(xx,torch.from_numpy(a),torch.from_numpy(h),bin_id)
            out.append(torch.stack([p,c[:,-1].sigmoid(),c[idx,bin_id].sigmoid(),g[idx,bin_id].exp(),g[:,-1].exp()],1))
        return torch.stack(out).mean(0).numpy()
    def predict(self,xy,st):
        context=field31(xy[:,:31]);answer=np.empty((len(st),5))
        for size in W:
            sub=np.flatnonzero(st==size)
            if not len(sub):continue
            x=xy[sub,:size];q,k=xyz(x)
            answer[sub]=self.infer(q,k,st[sub],local(q,k,x,context[sub]))
        return answer
def train():
    start=perf_counter()
    r,ix,w,q,k,ext,eq,ei,target=source();n=r.length.values
    Y=targets(r).astype('f');prob=np.full((5,len(r),5),np.nan)
    end=np.where(n>=119,6,(n-31)//15)
    rows=[]
    for i,animal in enumerate(BOARS):
        held=r.ID1.values==animal
        train=(~held)&r.valid.values&(n<=119)
        cal=calibrate(eq[train[ei]],target[ei[train[ei]],:3])
        t=np.flatnonzero(train[ix]);assert not held[ix[t]].any()
        features=build(q[t],k[t],w[t],ext[t],cal)
        wt=fit(*features,(w[t]-31)//15,end[ix[t]],Y[ix[t]],SEEDS)
        del features
        np.savez_compressed(M15/f'joint{i}.npz',fold=i,**wt,**cal)
        model=Expert15(i)
        for v in np.array_split(np.flatnonzero(held[ix]),14):
            prob[(w[v]-31)//15,ix[v]]=model.infer(q[v],k[v],w[v],ext[v])
        print(animal,len(t),round(perf_counter()-start,2),flush=True)
        rows.append(dict(held=animal,n_windows=len(t),n_train=train.sum(),n_cal=train[ei].sum(),boars=','.join(np.unique(r.ID1.values[train]))))
    np.testing.assert_array_equal(np.isfinite(prob).all(2),np.asarray(W)[:,None]<=n)
    put(pd.DataFrame(rows),'联合训练划分.csv')
    np.savez_compressed(C15/'joint.npz',row=r.row,prob=prob)
if __name__=='__main__':train()