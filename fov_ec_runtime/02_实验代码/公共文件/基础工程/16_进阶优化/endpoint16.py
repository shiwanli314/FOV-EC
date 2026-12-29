"""Probabilistic endpoint reading from the coordinates actually received.
Only for a confirmed interruption. A full observed terminal label is an outcome, never an input.
"""
from buffer16 import *
from torch import nn
from torch.nn import functional as F
def design_end(q,k,ext,px,n,cal):
    v,a,p=apply_pixel(q,px,cal).T
    sl=76.8*k[:,0]/(n-12)
    m=np.column_stack([v-97,a-3.5,.32*v-sl,.71*v-p])
    scale=(55./n)**.5
    widths=scale[:,None]*np.array([[4.,.18,1.3,2.8]])
    z=m/widths
    A=np.column_stack([v,a,p,sl,n/119,scale,v-a*24,m,z.clip(-4,4),np.sort(z.clip(-4,4)),
                 v-q[:,0],a-q[:,1],p-q[:,2],q[:,3:],k[:,:15],ext[:,9:20],px[:,::4]])
    return A.astype('f'),np.column_stack([v,a,p,sl,scale]).astype('f')
class Calibrator(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Dropout(.2),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,10))
    def forward(self,x,base):
        y=self.layers(x)
        v,a,p,s,g=base.unbind(1)
        units=g[:,None]*torch.tensor([3.8,.17,.35,.30])[None,:]
        mu=base[:,:4]+units*y[:,:4]*.6
        sd=units*(.22+F.softplus(y[:,4:8]-.35))
        v,a,p,s=mu.unbind(1)
        sv,sa,sp,ss=sd.unbind(1)
        # Velocity must exceed the largest of three bounds. Dispersion is propagated to the tightest bound.
        bounds=torch.stack([torch.full_like(v,97.),s/.32,p/.71],1)
        b,j=bounds.max(1)
        noise=torch.stack([sv*0,ss/.32,sp/.71],1).gather(1,j[:,None]).squeeze(1)
        V=(v-b)/torch.sqrt(sv**2+noise**2)
        A=(a-3.5)/sa
        margins=torch.stack([V,A],1)
        lp=F.logsigmoid(margins)
        joint=lp.sum(1)-torch.sigmoid(y[:,8])*lp.max(1).values
        val=joint-torch.log(-torch.expm1(joint.clamp(max=-1e-6)))+.4*y[:,9]
        return val,mu,sd,units,margins
def fit(xx,base,truth):
    mean=xx.mean(0,dtype=float).astype('f');sd=xx.std(0,dtype=float).clip(.001).astype('f')
    tx=torch.from_numpy(((xx-mean)/sd).clip(-5,5));a=torch.from_numpy(base);t=torch.from_numpy(truth)
    arrays={}
    for seed in [4201,6113,761,8753]:
        torch.manual_seed(seed);net=Calibrator(xx.shape[1])
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.05)
        for ep in range(1,16):
            if ep==11:opt.param_groups[0]['lr']=.0006
            for ids in torch.randperm(len(xx)).split(512):
                pred,mu,w,u,m=net(tx[ids],a[ids])
                v,al,p,s,y=t[ids].unbind(1)
                rules=torch.stack([(v>97)&(v*.32>s)&(v*.71>p),al>3.5],1).float()
                res=(t[ids,:4]-mu)/w
                obj=(2*F.softplus(res)-res+(w/u).log()).mean(1)
                e=F.binary_cross_entropy_with_logits(m,rules,reduction='none').mean(1)
                cls=F.binary_cross_entropy_with_logits(pred,y,reduction='none')
                loss=(cls+.45*e+.26*obj).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            if ep in (9,15):
                for key,x in net.state_dict().items():arrays.setdefault(key,[]).append(x.detach().numpy().copy())
    return dict(mean=mean,stdev=sd,**arrays)
class End16:
    def __init__(self,i):
        with np.load(M16/f'end_{i}.npz') as f:self.m=dict(f)
        assert self.m['fold']==i
        self.members=[]
        for j in range(len(self.m['layers.0.weight'])):
            net=Calibrator(len(self.m['mean']))
            net.load_state_dict({k:torch.from_numpy(self.m[k][j]) for k in net.state_dict()})
            self.members.append(net.eval())
    @torch.inference_mode()
    def infer(self,features,n):
        q,k,ext,rad,px=features
        xx,b=design_end(q,k,ext,px,n,self.m)
        x=torch.from_numpy(((xx-self.m['mean'])/self.m['stdev']).clip(-5,5))
        aux=torch.from_numpy(b)
        out=[torch.sigmoid(net(x,aux)[0]) for net in self.members]
        return torch.stack(out).mean(0).numpy().clip(1e-7,1-1e-7)
def build_end():
    r=roster();t=study(r);start=perf_counter()
    # Use paired donor endpoints spanning 31 through 119, including complete donor recordings.
    raw=pd.read_csv(ROOT/'02_原始数据'/'Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
    table=pd.read_csv(DETAIL/'linkage'/'linkage.csv',usecols=['n'])
    at=(table.n.cumsum().values-table.n.values)[r.row.values-1]
    n=r.length.values.clip(max=119)
    xy=raw[at[:,None]+np.minimum(np.arange(119)[None,:],n[:,None]-1)].astype('f')
    del raw
    q,k,ext,rad,px=feature_batch(xy,n)
    ref=t[['VCL','ALH','VAP','VSL']].to_numpy('f')
    Y=np.column_stack([ref,r.y]).astype('f')
    eligible=r.valid.values&(r.length.values<=119)
    coef=pd.read_csv(DETAIL/'linkage'/'scales.csv').set_index('held_out').scale
    ratio=r.ID1.map(coef).values/1.28
    np.testing.assert_allclose(q[eligible,:3]*ratio[eligible,None],t[['VCL_proxy','ALH_proxy','VAP_proxy']].values[eligible],atol=.0002,rtol=.00001)
    values=np.full(len(r),np.nan);records=[]
    for fold,animal in enumerate(BOARS):
        held=r.ID1.values==animal;donors=eligible&~held
        assert not (r.ID1.values[donors]==animal).any()
        cal=fit_pixel(q[donors],px[donors],ref[donors,:3])
        x,b=design_end(q[donors],k[donors],ext[donors],px[donors],n[donors],cal)
        weights=fit(x,b,Y[donors])
        np.savez_compressed(M16/f'end_{fold}.npz',fold=fold,**cal,**weights)
        model=End16(fold);ix=np.flatnonzero(held&(n<91))
        # Prediction for each possible observed exit; only the failed extension mask can request this score.
        values[ix]=model.infer([z[ix] for z in [q,k,ext,rad,px]],n[ix])
        records.append(dict(held=animal,N=donors.sum(),positive=r.y.values[donors].sum(),
                           donors=','.join(sorted(set(r.ID1.values[donors])))))
        print(animal,donors.sum(),round(perf_counter()-start,1),flush=True)
    np.savez_compressed(C16/'end.npz',row=r.row,prob=values)
    export(pd.DataFrame(records),'终点训练划分.csv')
def end_cache(r):
    with np.load(C16/'end.npz') as f:
        np.testing.assert_array_equal(r.row,f['row'])
        return f['prob']
def develop():
    bank=pack16();r=bank[0][0];ev=bank[3];d=v15data();tab=receive(r)
    end=end_cache(r);records=[]
    for j,rep in enumerate(PILOT):
        obs,aux,p=base_results(bank,d,j);h=obs['lost']
        delta_inputs(obs,tab)
        e=end[h];prev=tab['b1'][h];original=p[h]
        raw=expit(40*tab['raw1'][h]+odds(obs['cut'][h]))
        for key,b in [('net',e),('pool',.5*(prev+e)),('old',prev),('margin',.5*(raw+e))]:
            for mode in ['direct','log','anchor','upper','safety','mean','consensus','safe_log']:
                proposal=p.copy();proposal[h]=error_mix(original,b,obs['cut'][h],mode)
                stats=compact(ev,obs['st'],proposal)
                records.append(dict(rep=rep,method=key+'_'+mode,**stats))
    export(pd.DataFrame(records),'终点读取开发.csv')
if __name__=='__main__':build_end();develop()