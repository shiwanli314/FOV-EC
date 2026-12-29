"""Competing time windows fitted on donor trajectories. Compares spatial vs non-spatial information."""
from paths20 import *
from arc20 import BOARS20,torch,nn,F,perf_counter
from links20 import relations,rel_cache
def make_features(w,q,k,h,links):
    x=np.column_stack([w/119.,(119-w)/15,(w==106),q[:,:9],q[:,25:34],k[:,:17],h[:,:64]])
    return x.astype('f') if links is None else np.column_stack([x,links]).astype('f')
def net(width):
    return nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Dropout(.16),nn.Linear(64,32),nn.SiLU(),nn.Dropout(.12),nn.Linear(32,4))
def fit(X,y):
    mu=X.mean(0,dtype=float).astype('f');std=X.std(0,dtype=float).clip(.002).astype('f')
    x=torch.from_numpy(((X-mu)/std).clip(-5,5));tar=torch.from_numpy(y)
    pars=dict(mu=mu,std=std)
    for seed in [1009,8143]:
        torch.manual_seed(seed)
        m=net(x.shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.005,weight_decay=.08)
        for ep in range(12):
            if ep==8:opt.param_groups[0]['lr']=.001
            for ix in torch.randperm(len(x)).split(1536):
                a=m(x[ix]);t=tar[ix]
                loss=F.cross_entropy(a,t)+.4*F.binary_cross_entropy(a.softmax(1)[:,0],(t==0).float())
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if ep in (7,11):
                for k,v in m.state_dict().items():pars.setdefault(k,[]).append(v.detach().numpy().copy())
    return pars
class Life:
    def __init__(self,i,spatial):
        with np.load(WEIGHTS/f'life{i}_{int(spatial)}.npz') as f:self.d=dict(f)
        assert i not in self.d['donors'] and i==self.d['fold']
        self.spatial=spatial;self.models=[]
        for j in range(len(self.d['0.bias'])):
            m=net(len(self.d['mu']))
            m.load_state_dict({k:torch.from_numpy(self.d[k][j]) for k in m.state_dict()});self.models.append(m.eval())
    @torch.inference_mode()
    def predict(self,x):
        a=torch.from_numpy(((x-self.d['mu'])/self.d['std']).clip(-5,5))
        p=torch.stack([m(a).softmax(1) for m in self.models]).mean(0).numpy()
        return np.column_stack([p[:,0],p[:,1]+p[:,2],p[:,3]])
    def from_prefix(self,x,first,ids,peer):
        from smooth18 import history,xyz
        u=relations(x,first,ids) if self.spatial else None
        return self.predict(make_features(np.full(len(x),x.shape[1]),*xyz(x),history(x,peer),u))
def train_life():
    if not (P/'relations.npz').exists():rel_cache()
    t0=perf_counter();r=original()
    with np.load(ROOT/'18_扩展版再优化/缓存/kin.npz') as f:
        ix,w,q,k,h=[f[n] for n in ('ix','w','q','k','hist')]
        np.testing.assert_array_equal(f['row'],r.row)
    with np.load(P/'relations.npz') as f:
        np.testing.assert_array_equal(ix,f['ix']);np.testing.assert_array_equal(w,f['w'])
        context=f['data']
    n=r.length.values[ix]
    valid=(n<=119)&r.valid.values[ix]
    labels=np.where(n>=119,3,np.where(n-w<15,0,np.where(n-w<30,1,2))).astype('int64')
    for spatial in [True,False]:
        x=make_features(w,q,k,h,context if spatial else None)
        pred=np.full((6,len(r),3),np.nan,'f')
        for i,name in enumerate(BOARS20):
            test=r.ID1.values[ix]==name
            train=valid&~test
            donors=[j for j in range(5) if i!=j]
            assert set(r.ID1.values[ix[train]])==set(BOARS20[j] for j in donors)
            np.savez(WEIGHTS/f'life{i}_{int(spatial)}.npz',fold=i,donors=donors,**fit(x[train],labels[train]))
            pred[(w[test]-31)//15,ix[test]]=Life(i,spatial).predict(x[test])
            print('spatial',spatial,name,round(perf_counter()-t0,1),flush=True)
        np.testing.assert_array_equal(np.isfinite(pred).all(2),np.arange(31,107,15)[:,None]<=r.length.values)
        np.savez(P/f'life_{int(spatial)}.npz',row=r.row.values,pred=pred)
if __name__=='__main__':train_life()
