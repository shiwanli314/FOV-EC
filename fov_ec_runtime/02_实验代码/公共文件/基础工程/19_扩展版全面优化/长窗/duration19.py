"""Conditional mixture over residual durations, fitted on genuine donor labels through 119."""
from geo19 import *
def design(a,b,local,w):
    w=w.astype(float)
    v,h,p,s,sv,sh,sp,ss,px=local.T
    r=76.8*a[:,3]/(w-12)
    margin=np.column_stack([(v-97)/sv,(h-3.5)/sh,(.71*v-p)/(.71*sv+sp),(.32*v-r)/(.32*sv+ss)])
    x=np.column_stack([a,local,local[:,:3]-a[:,:3],margin.clip(-5.,5.),r-s])
    # Three integration points represent early disappearance, intermediate disappearance,
    # and finishing close to the maximum follow-up time.
    steps=np.array([1,6,13]);t=steps[None,:]
    expand=lambda x:np.broadcast_to(x[:,None],(len(x),3))
    peak=a[:,3,None]*76.8/(w[:,None]+t-12.)
    arcs=b[:,steps,:]*76.8/(w[:,None,None]+t[:,:,None]-12.)
    f=t/(w[:,None]-1+t);g=t/(w[:,None]-12+t)
    paths=np.concatenate([np.stack([expand(z) for z in [v,h,p,sv,sh,sp,ss]]+[peak,f,g],2),arcs],2)
    hint=np.concatenate([np.stack([f,g,(.32*expand(v)-peak)/(1.3+11*g),expand((v-97)/sv),expand((h-3.5)/sh)],2),arcs/(1.+10*g[:,:,None])],2)
    return x.astype('f'),paths.astype('f'),hint.clip(-5,5).astype('f')
class Hazard(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(d,56),nn.SiLU(),nn.Dropout(.23),nn.Linear(56,28),nn.SiLU(),nn.Dropout(.12))
        self.mass=nn.Linear(28,3)
        self.head=nn.Sequential(nn.Linear(40,26),nn.SiLU(),nn.Linear(26,18))
    def forward(self,x,b,hint):
        q=self.embed(x);mass=self.mass(q).log_softmax(1)
        latent=self.head(torch.cat([q[:,None,:].expand(-1,3,-1),hint],2))
        v,a,p,sv,sa,sp,ss,base,f,g=b[:,:,:10].unbind(-1)
        h=latent
        v=v+h[:,:,0]*(.5*sv+14*f)
        a=a+h[:,:,1]*(.5*sa+.75*g)
        p=p+h[:,:,2]*(.5*sp+8.*g)
        wt=h[:,:,3:11].softmax(2)
        r=base+(wt[:,:,1:]*b[:,:,10:]).sum(2)+g*5*F.softplus(h[:,:,11]-1.)
        mean=torch.stack([v,a,p,r],2)
        scale0=torch.stack([sv+10*f,sa+.51*g,sp+13*g,ss+12*g],2)
        scale=scale0*(.18+F.softplus(h[:,:,12:16]-.35))
        sv,sa,sp,sr=scale.unbind(-1)
        margins=torch.stack([(v-97)/sv,(a-3.5)/sa,(.32*v-r)/torch.sqrt((.32*sv)**2+sr**2),(.71*v-p)/torch.sqrt((.71*sv)**2+sp**2)],2)
        vel=margins[:,:,[0,2,3]].amin(2)
        lp=F.logsigmoid(1.65*torch.stack([vel,margins[:,:,1]],2))
        lj=lp.sum(2)-h[:,:,16].sigmoid()*lp.amax(2)
        logit=lj-torch.log(-torch.expm1(lj.clamp(max=-1e-6)))+.2*h[:,:,17]
        return mass,logit,mean,scale,scale0,margins
def fit(x,b,h,y,label,real,seeds):
    mu=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.001).astype('f')
    data=[torch.from_numpy(z) for z in [((x-mu)/sd).clip(-5,5),b,h,y,label.astype('int64'),real.astype('f')]]
    weights={}
    for seed in seeds:
        torch.manual_seed(seed);model=Hazard(len(mu))
        params=list(model.parameters());it=0
        one=[torch.zeros_like(v) for v in params];two=[torch.zeros_like(v) for v in params]
        for ep in range(1,17):
            lr=.005 if ep<12 else .001
            for ids in torch.randperm(len(x)).split(512):
                xx,bb,hh,t,k,ob=[z[ids] for z in data]
                mass,logits,means,scales,initial,margin=model(xx,bb,hh)
                idx=torch.arange(len(ids));select=lambda p:p[idx,k]
                error=(select(means)-t[:,:4])/select(scales)
                nll=(.5*error.square().clip(max=64)+(select(scales)/select(initial)).log()).mean(1)
                cls=F.binary_cross_entropy_with_logits(select(logits),t[:,4],reduction='none')
                tasks=F.binary_cross_entropy_with_logits(select(margin)*1.65,t[:,5:9],reduction='none').mean(1)
                total=(mass.exp()*logits.sigmoid()).sum(1)
                combo=F.binary_cross_entropy(total.clip(1.e-7,1.-1.e-7),t[:,4],reduction='none')
                loss=((.38+.62*ob)*(cls+.35*tasks+.42*nll)+ob*(.3*combo-.24*select(mass))).mean()
                it+=1;model.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(params,2.)
                with torch.no_grad():
                    for p,m,v in zip(params,one,two):
                        m.lerp_(p.grad,.1);v.mul_(.99).addcmul_(p.grad,p.grad,value=.01)
                        p.mul_(1.-lr*.018).addcdiv_(m,v.sqrt().add_(1.e-7),value=-lr*np.sqrt(1-.99**it)/(1-.9**it))
            if ep in (9,16):
                for key,value in model.state_dict().items():weights.setdefault(key,[]).append(value.numpy().copy())
    return dict(mu=mu,sd=sd,**weights)
class Prediction:
    def __init__(self,i):
        with np.load(DIR/f'duration_{i}.npz') as f:
            self.m=dict(f)
        assert self.m['fold']==i and i not in self.m['donors']
        self.nets=[]
        for k in range(len(self.m['mass.bias'])):
            net=Hazard(len(self.m['mu']))
            net.load_state_dict({name:torch.from_numpy(self.m[name][k]) for name in net.state_dict()})
            self.nets.append(net.eval())
    @torch.inference_mode()
    def predict(self,x,b,g):
        z=torch.from_numpy(((x-self.m['mu'])/self.m['sd']).clip(-5,5))
        out=[]
        for model in self.nets:
            mass,logits,mean,scale,_,margins=model(z,torch.from_numpy(b),torch.from_numpy(g))
            p=logits.sigmoid();w=mass.exp()
            out.append(torch.column_stack([(p*w).sum(1),p[:,2],p[:,1],p[:,0],w[:,2],margins[:,2],mean[:,2],scale[:,2]]))
        return torch.stack(out).mean(0).numpy()
def build():
    begin=time.time()
    with np.load(DIR/'geom.npz') as f:a,b,ix,w,j,row=[f[k] for k in ['a','b','ix','w','grp','row']]
    with np.load(OLD/'x.npz') as f:
        n=f['n'];animal=f['animal'];use=f['valid'];target=f['y'];y=f['truth']
        np.testing.assert_array_equal(row,f['row'])
    v,al,p,s=target.T
    truth=np.column_stack([target,y,v>97,al>3.5,v*.32>s,v*.71>p]).astype('f')
    np.testing.assert_array_equal(truth[use,5:].all(1),y[use])
    lab=np.searchsorted([3,10],n[ix]-w)
    scores=np.full((len(n),17),np.nan)
    for i in range(5):
        train=use[ix]&(animal[ix]!=i);test=(j==2)&(animal[ix]==i)
        local=np.load(DIR/f'local_{i}.npy')
        def get(m):return design(a[m],b[m],local[m],w[m])
        assert np.isfinite(local[train]).all()
        weights=fit(*get(train),truth[ix[train]],lab[train],(j==2)[train],[331,8129,4291])
        np.savez_compressed(DIR/f'duration_{i}.npz',fold=i,donors=np.unique(animal[ix[train]]),N=train.sum(),**weights)
        model=Prediction(i);scores[ix[test]]=model.predict(*get(test))
        print(i,train.sum(),test.sum(),round(time.time()-begin,1),flush=True)
    assert np.array_equal(np.isfinite(scores).all(1),n>=106)
    np.savez_compressed(DIR/'duration.npz',row=row,scores=scores)
if __name__=='__main__':build()