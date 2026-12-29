"""Kinematic forecasts built strictly on a purchased prefix. No identifiers as model inputs."""
from paths20 import *
from time import perf_counter
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
BOARS20=('balder','berthrand','emperador','heimdall','loki')
def rotation(x):
    # Eight overlapping segments from early to recent motion, in coordinates relative to final radius.
    n,w=x.shape[:2]
    assert w in (31,46,61,76,91,106) and np.isfinite(x).all()
    z=x[:,:,0].astype(float)+1j*x[:,:,1]
    d=np.diff(z,axis=1)
    sm=(z[:,12:]-z[:,2:-10])/10.
    a=np.cumsum(sm[:,1:],axis=1); last=a[:,-1:];peak=np.max(abs(a),axis=1)
    unit=last.conj()/(abs(last)+.02)
    f=sm[:,1:]*unit
    p=a*unit
    h=d[:,12:]
    maxlag=w-13
    L=max(5,int(round(maxlag/5)))
    index=np.rint(np.linspace(0,maxlag-L,8)).astype(int)[:,None]+np.arange(L)
    mean=lambda t:t[:,index].mean(2)
    delta=lambda t:t[:,index[:,-1]]-t[:,index[:,0]]
    center=mean(p);vec=mean(f)
    omega=np.angle((f[:,index[:,1:]]*f[:,index[:,:-1]].conj()).mean(2))
    radial=mean((f*p.conj())/(abs(p)+.01))
    osc=mean(abs(h.real*(1+1j)+sm[:,1:]))
    seq=np.stack([mean(abs(h)),mean(abs(h.real)),osc,mean(abs(f)),vec.real,vec.imag,abs(vec),
        abs(radial.imag),radial.real,omega,omega*vec.imag,center.real,center.imag,abs(center),delta(abs(p)),
        delta(f).real,delta(f).imag,mean(abs(p))-peak[:,None],mean(abs(h)**2)-mean(abs(h))**2],axis=2)
    # Project observed tangents for a straight path and rotating arcs at different time scales.
    t=np.array([.08,.32,.60,.86,1.])[None,:]*(119-w)
    arcs=[];extra=[]
    for lag,window in [(4,7),(8,15),(12,36),(6,90)]:
        u=sm[:,-max(lag+2,window):]
        cross=u[:,lag:]*u[:,:-lag].conj()
        rho=cross.sum(1);turn=np.angle(rho)/lag
        coherence=abs(rho)/(abs(cross).sum(1)+.01)
        v=f[:,-min(window,8):].mean(1)
        # instantaneous direction and circular speed corrected for averaging over trailing velocities
        vv=v*np.exp(.5j*turn*(min(window,8)-1))
        def project(r):
            phase=t*turn[:,None]*r
            return abs(abs(last)+vv[:,None]*t*np.exp(.5j*phase)*np.sinc(phase/(2*np.pi)))
        curve=np.maximum.accumulate(np.maximum(project(1),peak[:,None]),axis=1)
        line=np.maximum.accumulate(np.maximum(abs(abs(last)+v[:,None]*t),peak[:,None]),axis=1)
        arcs.extend([curve,line])
        extra.extend([coherence,abs(turn),turn*v.imag,abs(v),v.real,abs(v.imag),
                       (curve[:,-1]-peak)/(119-w),(line[:,-1]-peak)/(119-w)])
    for lag in (2,4,7,11,14):
        c=d[:,lag:]*d[:,:-lag].conj()
        u=c.mean(1)/(abs(c).mean(1)+.01)
        extra.extend([u.real,abs(u.imag),abs(u)])
    return seq.astype('f'),np.column_stack(extra).astype('f'),np.stack(arcs,axis=2).astype('f')
def design20(seq,extra,arcs,q,k,h,local,w):
    v,a,b=local[:,:3].T
    peak=k[:,0]; now=76.8*peak/(w-12)
    margin=np.column_stack([(v-97)/5,(a-3.5)/.2,(.71*v-b)/5,(.32*v-now)/5])
    rem=(119-w[:,None])*np.array([.08,.32,.60,.86,1.])[None,:]
    reach=w[:,None]+rem
    g=rem/(reach-12);unit=76.8/(reach-12)
    radii=np.concatenate((np.broadcast_to(peak[:,None,None],arcs[:,:,:1].shape),arcs),axis=2)*unit[:,:,None]
    sd=1.2+12*g
    lin=(.32*v[:,None,None]-radii)/sd[:,:,None]
    dirs=np.stack([rem/88,g,(reach==119),reach/119,(v[:,None]-97)/(2.5+16*g),
                  (a[:,None]-3.5)/(.13+.70*g),(.71*v[:,None]-b[:,None])/(2+14*g)],axis=2)
    # Regularise high-dimensional features by keeping the signed distance from each decision boundary.
    xx=np.column_stack([w/119,v,a,b,now,v-25*a,margin,margin.clip(-2,2),local[:,4:8],
                        local[:,:3]-q[:,:3],k[:,:32],h[:,:44],h[:,55:70],extra])
    return xx.astype('f'),seq,np.concatenate([dirs,lin],axis=2).clip(-7,7).astype('f')
def cache():
    r=original()
    with np.load(ROOT/'17_扩展版深度优化/终点/seq.npz') as f:
        xy=f['xy']
        np.testing.assert_array_equal(f['n'],r.length.clip(upper=119))
    with np.load(ROOT/'18_扩展版再优化/缓存/kin.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        ix,w=f['ix'],f['w']
    store=None
    for s in np.unique(w):
        for idx in np.array_split(np.flatnonzero(w==s),20):
            seq=rotation(xy[ix[idx],:s])
            if store is None:store=[np.empty((len(w),*v.shape[1:]),'f') for v in seq]
            for dest,src in zip(store,seq):dest[idx]=src
    np.savez(P/'arc_features.npz',ix=ix,w=w,seq=store[0],extra=store[1],arcs=store[2])
class Dynamic(nn.Module):
    def __init__(self,width,channels):
        super().__init__()
        self.seg=nn.Sequential(nn.Linear(channels,18),nn.SiLU(),nn.Linear(18,12),nn.SiLU())
        self.seq=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Dropout(.15))
        self.main=nn.Sequential(nn.Linear(width,80),nn.SiLU(),nn.Dropout(.21))
        self.latent=nn.Sequential(nn.Linear(112,48),nn.SiLU(),nn.Dropout(.10))
        self.mix=nn.Linear(48,5)
        self.out=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,19))
    def forward(self,x,u,h):
        a=self.seq(self.seg(u).flatten(1))
        z=self.latent(torch.cat([a,self.main(x)],1))
        pri=self.mix(z)
        par=self.out(torch.cat([z[:,None,:].expand(-1,5,-1),h],2))
        l=(par[:,:,:9].softmax(2)*h[:,:,7:]).sum(2)
        base=torch.cat([h[:,:,4:7],l[:,:,None]],2)
        m=(base+par[:,:,9:13])*torch.exp(.85*par[:,:,13:17].tanh())
        logpass=F.logsigmoid(1.6*m)
        dep=par[:,:,17].sigmoid()
        lp=dep*logpass.amin(2)+(1-dep)*logpass.sum(2)
        score=lp-torch.log(-torch.expm1(lp.clamp(max=-1e-6)))+.6*par[:,:,18]
        return pri,score,m
def scale(arrays,norm=None):
    out=[];state={}
    for a,key in zip(arrays[:2],('global','local')):
        b=a.reshape(-1,a.shape[-1])
        mu,sd=(b.mean(0,dtype=float).astype('f'),b.std(0,dtype=float).clip(.001).astype('f')) if norm is None else (norm[key+'_m'],norm[key+'_sd'])
        state[key+'_m']=mu;state[key+'_sd']=sd
        out.append(torch.from_numpy(((a-mu)/sd).clip(-5,5)))
    return out+[torch.from_numpy(arrays[2])],state
def train(inputs,t,y):
    X,wt=scale(inputs)
    X+=[torch.from_numpy(t.astype('int64')),torch.from_numpy(y)]
    for seed in (3197,7163):
        torch.manual_seed(seed)
        model=Dynamic(X[0].shape[-1],X[1].shape[-1])
        opt=torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.045)
        for ep in range(1,15):
            if ep==10:opt.param_groups[0]['lr']=.00085
            for rows in torch.randperm(len(t)).split(1024):
                x,u,h,labels,y0=[v[rows] for v in X]
                mass,s,m=model(x,u,h)
                picked=torch.arange(len(x)),labels
                p=(mass.softmax(1)*s.sigmoid()).sum(1)
                loss=F.binary_cross_entropy_with_logits(s[picked],y0[:,4])
                loss+=.8*F.binary_cross_entropy(p.clamp(1e-7,1-1e-7),y0[:,4])
                loss+=.38*F.cross_entropy(mass,labels)
                loss+=.45*F.binary_cross_entropy_with_logits(1.6*m[picked],y0[:,:4])
                loss+=.22*F.binary_cross_entropy_with_logits(1.6*m[picked][:,3],y0[:,3])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            if ep in (9,14):
                for key,v in model.state_dict().items():wt.setdefault(key,[]).append(v.detach().numpy().copy())
    return wt
class Arc20:
    def __init__(self,i):
        with np.load(WEIGHTS/f'arc{i}.npz') as f:self.w=dict(f)
        assert i==self.w['fold'] and i not in self.w['donors']
        self.nets=[]
        for j in range(len(self.w['mix.bias'])):
            model=Dynamic(len(self.w['global_m']),len(self.w['local_m']))
            model.load_state_dict({k:torch.from_numpy(self.w[k][j]) for k in model.state_dict()})
            self.nets.append(model.eval())
    @torch.inference_mode()
    def infer(self,x):
        inputs,_=scale(x,self.w)
        preds=[]
        for net in self.nets:
            p,s,m=net(*inputs);active=p.softmax(1);cond=s.sigmoid()
            preds.append(torch.column_stack([(active*cond).sum(1),cond,active,((1.6*m).sigmoid()*active[:,:,None]).sum(1)]))
        return torch.stack(preds).mean(0).numpy()
    def from_prefix(self,x,peer,local):
        from smooth18 import history,xyz,priors
        w=np.full(len(x),x.shape[1])
        return self.infer(design20(*rotation(x),*xyz(x),history(x,peer),priors(local,x,w),w))
def build():
    t0=perf_counter()
    if not (P/'arc_features.npz').exists():cache()
    print('kinematics ready',round(perf_counter()-t0),flush=True)
    r=original()
    with np.load(ROOT/'18_扩展版再优化/缓存/kin.npz') as d:
        ix,w,q,k,h=(d[s] for s in ['ix','w','q','k','hist'])
        np.testing.assert_array_equal(d['row'],r.row)
    with np.load(P/'arc_features.npz') as d:
        np.testing.assert_array_equal(ix,d['ix']);np.testing.assert_array_equal(w,d['w'])
        seq,extra,arcs=[d[s] for s in ['seq','extra','arcs']]
    T=pd.read_csv(ROOT/'03_实验结果/明细/linkage/linkage.csv').iloc[r.row.values-1]
    np.testing.assert_array_equal(T.n,r.length);np.testing.assert_array_equal(T.ID2,r.ID2)
    truth=np.column_stack([T.VCL>97,T.ALH>3.5,T.WOB<.71,T.LIN<.32,r.y]).astype('f')
    valid=r.valid.values[ix]&(r.length.values[ix]<=119)
    np.testing.assert_array_equal(truth[ix[valid],:4].all(1),truth[ix[valid],4])
    n=r.length.values[ix]
    t=np.where(n>=119,4,np.searchsorted([.2,.46,.74],(n-w)/(119-w)))
    pred=np.full((6,len(r),15),np.nan,'f');log=[]
    for i,name in enumerate(BOARS20):
        local=np.load(ROOT/f'18_扩展版再优化/缓存/prior{i}.npy')
        def features(s):return design20(seq[s],extra[s],arcs[s],q[s],k[s],h[s],local[s],w[s])
        test=r.ID1.values[ix]==name
        fit=~test&valid
        donors=[j for j in range(5) if j!=i]
        assert set(r.ID1.values[ix[fit]])==set(BOARS20[j] for j in donors)
        weights=train(features(fit),t[fit],truth[ix[fit]])
        np.savez(WEIGHTS/f'arc{i}.npz',fold=i,donors=donors,**weights)
        model=Arc20(i)
        for g in np.array_split(np.flatnonzero(test),16):pred[(w[g]-31)//15,ix[g]]=model.infer(features(g))
        log.append(dict(held=name,trained=','.join(BOARS20[j] for j in donors),tracks=np.unique(ix[fit]).size,windows=fit.sum(),test=test.sum()))
        print(name,round(perf_counter()-t0,2),flush=True)
    np.testing.assert_array_equal(np.isfinite(pred).all(2),np.arange(31,107,15)[:,None]<=r.length.values)
    np.savez(P/'arc20.npz',row=r.row.values,pred=pred)
    save(pd.DataFrame(log),'训练划分.csv')
if __name__=='__main__':build()
