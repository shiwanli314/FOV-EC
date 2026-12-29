"""Competing outcome heads coupled to kinetic forecasts and a time-to-end model."""
from velocity19 import *
from time import perf_counter
torch.set_num_threads(1)
def design(q,k,hist,local,vel,w,sig):
    dense,g,h=design18(q,k,hist,local,vel,w)
    # Three conditional populations: imminent end, later end, and recording limit.
    prior=np.stack([h[:,0],.5*(h[:,1]+h[:,2]),h[:,4]],1)
    x=np.column_stack([dense[:,:62],hist[:,:44],hist[:,68:91],sig,dense[:,-6:]])
    return x.astype('f'),prior.astype('f')
class Risk(nn.Module):
    def __init__(self,num):
        super().__init__()
        self.translate=nn.Sequential(nn.Linear(num,112),nn.SiLU(),nn.Dropout(.19),
                                     nn.Linear(112,56),nn.SiLU(),nn.Dropout(.14))
        self.mass=nn.Linear(56,3)
        self.aux=nn.Linear(56,3)
        self.net=nn.Sequential(nn.Linear(67,40),nn.SiLU(),nn.Linear(40,11))
    def forward(self,t,h):
        x=self.translate(t)
        mass=self.mass(x)
        vals=self.net(torch.cat([x[:,None,:].expand(-1,3,-1),h],2))
        v,a,l=h[:,:,5:8].unbind(2)
        u=(vals[:,:,0:3].softmax(2)*h[:,:,8:11]).sum(2)
        # Side displacement and speed may trade off; expansion can break a radial bound.
        z=torch.stack([v,a,l,u],2)
        z=(z+vals[:,:,3:7])*torch.exp(.75*vals[:,:,7:8].tanh())
        crit=z.amin(2);joint=F.logsigmoid(1.7*z).sum(2)
        corr=vals[:,:,8].sigmoid()
        lp=corr*joint+(1.-corr)*F.logsigmoid(1.7*crit)
        logits=lp-torch.log(-torch.expm1(lp.clamp(max=-1e-6)))+.55*vals[:,:,9]
        return mass,logits,z,vals[:,:,10],self.aux(x)
def train(x,h,t,y):
    mu=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.002).astype('f')
    X=[torch.from_numpy(a) for a in [((x-mu)/sd).clip(-5,5),h,t.astype('int64'),y]]
    pars={};bce=F.binary_cross_entropy_with_logits
    for seed in (1027,6301):
        torch.manual_seed(seed);model=Risk(x.shape[1])
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.035)
        for ep in range(1,16):
            if ep==11:opt.param_groups[0]['lr']=.0007
            for ii in torch.randperm(len(x)).split(1024):
                a,g,kind,labels=[s[ii] for s in X]
                mass,l,z,free,aux=model(a,g)
                target=labels[:,4]
                p=(l.sigmoid()*mass.softmax(1)).sum(1)
                pick=lambda b:b[torch.arange(len(a)),kind]
                loss=bce(pick(l),target)+.55*F.binary_cross_entropy(p.clamp(1.e-7,1.-1.e-7),target)
                loss+=.60*bce(1.7*pick(z),labels[:,:4])+.30*bce(pick(free),target)+.25*F.cross_entropy(mass,kind)
                loss+=.20*bce(aux[:,0],target)+.14*bce(aux[:,1:],labels[:,5:])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if ep in [10,15]:
                for k,v in model.state_dict().items():pars.setdefault(k,[]).append(v.detach().numpy().copy())
    return dict(mu=mu,sd=sd,**pars)
class Risk19:
    def __init__(self,i):
        self.i=i;self.cal=cal16(i)
        with np.load(WEIGHT19/f'risk{i}.npz') as f:self.d=dict(f)
        assert int(self.d['fold'])==i and i not in self.d['train']
        self.nets=[]
        for j in range(len(self.d['mass.bias'])):
            m=Risk(len(self.d['mu']))
            m.load_state_dict({k:torch.from_numpy(self.d[k][j]) for k in m.state_dict()})
            self.nets.append(m.eval())
    @torch.inference_mode()
    def infer(self,x,h):
        u=torch.from_numpy(((x-self.d['mu'])/self.d['sd']).clip(-5,5))
        hint=torch.from_numpy(h);out=[]
        for m in self.nets:
            mass,l,z,free,aux=m(u,hint);wt=mass.softmax(1);p=l.sigmoid()
            average=lambda x:(wt*x).sum(1)
            out.append(torch.column_stack([average(p),p,wt,average(free.sigmoid()),aux.sigmoid(),
                         (wt[:,:,None]*(1.7*z).sigmoid()).sum(1)]))
        return torch.stack(out).mean(0).numpy()
    def predict(self,x,peer,local):
        q,k=xyz(x);vel=apply_pixel(q,pixel(x),self.cal)
        w=np.full(len(x),x.shape[1])
        return self.infer(*design(q,k,history(x,peer),priors(local,x,w),vel,w,signature(x)))
def build():
    r=roster();df=study(r);start=perf_counter()
    with np.load(CACHE18/'kin.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        ix,w,q,k,px,hist=[f[x] for x in ['ix','w','q','k','px','hist']]
    with np.load(CACHE19/'motion.npz') as f:
        np.testing.assert_array_equal(f['ix'],ix);np.testing.assert_array_equal(f['w'],w)
        sig=f['signature']
    v,a,p,s=df[['VCL','ALH','VAP','VSL']].values.T
    n=r.length.to_numpy()
    target=np.column_stack([v>97,a>3.5,.71*v>p,.32*v>s,r.y.values,n==119,n<61]).astype('f')
    np.testing.assert_array_equal(target[:,:4].all(1),r.y)
    valid=r.valid.values[ix]&(n[ix]<=119)
    labels=np.where(n[ix]>=119,2,np.where(n[ix]-w<15,0,1))
    pred=np.full((6,len(r),15),np.nan,'f');rows=[]
    for i,boar in enumerate(BOARS):
        held=r.ID1.values[ix]==boar;keep=valid&~held
        x0=np.load(CACHE18/f'prior{i}.npy')
        vel=apply_pixel(q,px,cal16(i))
        def take(j):return design(q[j],k[j],hist[j],x0[j],vel[j],w[j],sig[j])
        donors=[j for j in range(5) if j!=i]
        assert set(r.ID1.values[ix[keep]])==set(BOARS[j] for j in donors)
        weights=train(*take(keep),labels[keep],target[ix[keep]])
        np.savez(WEIGHT19/f'risk{i}.npz',fold=i,train=donors,**weights)
        model=Risk19(i)
        for j in np.array_split(np.flatnonzero(held),20):pred[(w[j]-31)//15,ix[j]]=model.infer(*take(j))
        rows.append(dict(held=boar,donors=','.join(BOARS[j] for j in donors),trained=np.unique(ix[keep]).size,windows=keep.sum(),test=held.sum()))
        print(boar,round(perf_counter()-start,1),flush=True)
    np.testing.assert_array_equal(np.isfinite(pred).all(2),np.asarray(ALL_W)[:,None]<=n)
    np.savez(CACHE19/'risk.npz',row=r.row.values,prob=pred)
    write19(pd.DataFrame(rows),'前缀网络留猪划分.csv')
if __name__=='__main__':build()