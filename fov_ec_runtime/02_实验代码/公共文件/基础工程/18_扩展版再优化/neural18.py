"""Motion-constrained multi-horizon scoring at 31,46,61,76,91 and 106 points."""
from smooth18 import *
SEEDS18=(1251,2477)
class Multi(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(width,88),nn.SiLU(),nn.Dropout(.20),nn.Linear(88,44),nn.SiLU(),nn.Dropout(.13))
        self.which=nn.Linear(44,5)
        self.head=nn.Sequential(nn.Linear(55,32),nn.SiLU(),nn.Linear(32,12))
    def forward(self,x,guides,hints):
        z=self.body(x)
        logmass=self.which(z).log_softmax(1)
        y=self.head(torch.cat([z[:,None,:].expand(-1,5,-1),hints],2))
        v,a,p,sv,sa,sp,sr,base,arc,straight,f,g=guides.unbind(2)
        v=v+(.7*sv+15*f)*y[:,:,0]
        a=a+(.7*sa+.7*g)*y[:,:,1]
        p=p+(.7*sp+12*g)*y[:,:,2]
        weights=y[:,:,3:6].softmax(2)
        peak=base+arc*weights[:,:,1]+straight*weights[:,:,2]+11*g*F.softplus(y[:,:,6]-1.)
        med=torch.stack([sv+14*f,sa+.62*g,sp+14*g,sr+13*g],2)
        scale=med*(.15+F.softplus(y[:,:,7:11]-.35))
        sv,sa,sp,sr=scale.unbind(2)
        u=torch.stack([(v-97)/sv,(.32*v-peak)/torch.sqrt((.32*sv)**2+sr**2),
                       (.71*v-p)/torch.sqrt((.71*sv)**2+sp**2)],2)
        al=(a-3.5)/sa
        pairs=torch.stack([u.amin(2),al],2)
        ell=F.logsigmoid(1.55*pairs)
        ll=ell.sum(2)-torch.sigmoid(y[:,:,11])*ell.amax(2)
        q=ll.exp().clamp(0,1)
        return logmass,q,torch.stack([v,a,p,peak],2),scale,med,torch.cat([u,al[:,:,None]],2)
def train(x,guide,hint,labels,dt):
    mu=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.002).astype('f')
    X=[torch.from_numpy(t) for t in [((x-mu)/sd).clip(-5,5),guide,hint,labels,dt.astype('int64')]]
    weights={}
    for seed in SEEDS18:
        torch.manual_seed(seed);net=Multi(len(mu));opt=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.04)
        for ep in range(1,14):
            if ep==10:opt.param_groups[0]['lr']=.0007
            for ids in torch.randperm(len(x)).split(1024):
                a,b,c,t,d=[s[ids] for s in X]
                mass,p,mean,scale,typ,margins=net(a,b,c)
                rows=torch.arange(len(d));sel=lambda y:y[rows,d]
                target=t[:,8]
                err=(sel(mean)-t[:,:4])/sel(scale)
                nll=(torch.log(sel(scale)/sel(typ))+.5*err.square().clamp(max=49)).mean()
                loss=F.binary_cross_entropy(sel(p).clamp(1e-7,1.-1e-7),target)
                loss+=.6*F.binary_cross_entropy((mass.exp()*p).sum(1).clamp(1e-7,1.-1e-7),target)
                loss+=.28*F.binary_cross_entropy_with_logits(sel(margins)*1.55,t[:,4:8])+.38*nll+.20*F.nll_loss(mass,d)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            if ep in (8,13):
                for key,v in net.state_dict().items():weights.setdefault(key,[]).append(v.detach().numpy().copy())
    return dict(mu=mu,sd=sd,**weights)
class Forecaster:
    def __init__(self,i):
        with np.load(WEIGHT/f'horizon{i}.npz') as f:self.m=dict(f)
        assert int(self.m['fold'])==i
        self.nets=[];self.i=i
        for sid in range(len(self.m['which.bias'])):
            m=Multi(len(self.m['mu']))
            m.load_state_dict({k:torch.from_numpy(self.m[k][sid]) for k in m.state_dict()})
            self.nets.append(m.eval())
    @torch.inference_mode()
    def infer(self,x,g,h):
        t=torch.from_numpy(((x-self.m['mu'])/self.m['sd']).clip(-5,5))
        guide=torch.from_numpy(g);hint=torch.from_numpy(h);out=[]
        for net in self.nets:
            z,q,*_=net(t,guide,hint);mass=z.exp()
            out.append(torch.column_stack([(q*mass).sum(1),q[:,-1],q[:,0],q[:,1],mass[:,-1],mass[:,0]]))
        return torch.stack(out).mean(0).numpy()
    def predict(self,x,peer,local):
        return self.infer(*view17(self.i,x,peer,x.shape[1],local))
def build():
    r=roster();df=study(r);start=perf_counter()
    with np.load(CACHE18/'kin.npz') as f:
        np.testing.assert_array_equal(r.row,f['row'])
        ix,w,q,k,px,hist=[f[x] for x in ['ix','w','q','k','px','hist']]
    v,a,p,s=df[['VCL','ALH','VAP','VSL']].values.T
    target=np.column_stack([v,a,p,s,v>97,.32*v>s,.71*v>p,a>3.5,r.y.values]).astype('f')
    np.testing.assert_array_equal(target[:,4:8].all(1),r.y)
    n=r.length.values[ix];valid=r.valid.values[ix]&(n<=119)
    frac=(n-w)/(119.-w)
    labels=np.where(n>=119,4,np.searchsorted([.2,.48,.775],frac))
    pred=np.full((6,len(r),6),np.nan,dtype='f')
    folds=[]
    for i,boar in enumerate(BOARS):
        test=r.ID1.values[ix]==boar;fit=valid&~test
        x0=np.load(CACHE18/f'prior{i}.npy')
        v=apply_pixel(q,px,cal16(i))
        def take(mask):return design18(q[mask],k[mask],hist[mask],x0[mask],v[mask],w[mask])
        weights=train(*take(fit),target[ix[fit]],labels[fit])
        np.savez(WEIGHT/f'horizon{i}.npz',fold=i,**weights)
        predictor=Forecaster(i)
        for rows in np.array_split(np.flatnonzero(test),12):
            pred[(w[rows]-31)//15,ix[rows]]=predictor.infer(*take(rows))
        folds.append(dict(held=boar,training=','.join(sorted(set(r.ID1.values[ix[fit]]))),train_tracks=np.unique(ix[fit]).size,
                      train_windows=fit.sum(),held_windows=test.sum(),train_106=(fit&(w==106)).sum()))
        print(boar,round(perf_counter()-start,1),flush=True)
    np.testing.assert_array_equal(np.isfinite(pred).all(2),np.asarray(ALL_W)[:,None]<=r.length.values)
    np.savez(CACHE18/'future18.npz',row=r.row,prob=pred)
    write18(pd.DataFrame(folds),'六窗训练划分.csv')
if __name__=='__main__':build()