"""Conditional distribution of the remaining track duration from the visible prefix.
Only the first 31 points are used for between-track context. No endpoint metadata at inference.
"""
from horizon import *
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
def vicinity(x):
    assert np.isfinite(x[:,:31]).all()
    centers=x[:,26:31].astype('f',copy=False).mean(1)
    d=cdist(centers,centers);np.fill_diagonal(d,1000)
    return np.column_stack([np.full(len(x),np.log(len(x))),np.log1p(d.min(1).clip(max=150)),
                         (d<20).sum(1),(d<50).sum(1),(d<100).sum(1)])
def descriptors(x,context):
    n,w,_=x.shape
    x=x.astype(float);a=x[:,-3:].mean(1)
    def clearance(c):return np.minimum(c,[639.,479.]-c).min(axis=1)
    edge=clearance(a)
    cols=[np.full(n,w/119),np.log1p(edge),1/(edge+1),np.log1p(clearance(x[:,0])),
          edge-clearance(x[:,-11]),np.log1p(np.maximum(0,clearance(x[:,-1])))]
    for j in (4,12,24):
        d=(a-x[:,-3-j:-j].mean(1))/j
        for t in (6,15,45):
            ahead=clearance(a+t*d);cols.extend([np.tanh(ahead/6.),np.tanh(ahead/30.)])
        cols.extend([np.linalg.norm(d,axis=1),np.linalg.norm(d,axis=1)/(edge+1)])
    moves=np.diff(x,axis=1)
    speed=np.linalg.norm(moves,axis=2)
    for k in (4,10,30):
        s=speed[:,-k:];v=moves[:,-k:]
        cols.extend([s.mean(1),s.std(1),s.max(1),np.mean(s==0,1),np.mean(s>2,1),
                     np.linalg.norm(np.diff(v,axis=1),axis=2).mean(1),
                     np.linalg.norm(v.mean(1),axis=1)])
    return np.column_stack([context,*cols]).astype('f')
def build(n):
    return nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Dropout(.18),nn.Linear(48,24),
                         nn.SiLU(),nn.Linear(24,7))
def hazards(net,x,win):
    logits=net(x)
    mask=torch.arange(7)[None,:]<win[:,None]
    return logits.masked_fill(mask,-100.)
def learn(x,win,ends):
    mu=x.mean(0,dtype=float).astype('f');sd=x.std(0,dtype=float).clip(.001).astype('f')
    x=torch.from_numpy(((x-mu)/sd).clip(-5,5))
    win=torch.LongTensor(win);ends=torch.LongTensor(ends)
    bank={}
    for seed in SEEDS:
        torch.manual_seed(seed);net=build(x.shape[1])
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
        for epoch in range(12):
            if epoch==9:opt.param_groups[0]['lr']=.001
            for ii in torch.randperm(len(x)).split(512):
                pred=hazards(net,x[ii],win[ii]);loss=F.cross_entropy(pred,ends[ii])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        for k,v in net.state_dict().items():bank.setdefault(k,[]).append(v.detach().numpy().copy())
    return dict(mu=mu,sd=sd,**bank)
class Duration:
    def __init__(self,i):
        with np.load(MODEL/f'duration_{i}.npz') as f:self.m=dict(f)
        assert int(self.m['fold'])==i
        self.nets=[]
        for j in range(len(SEEDS)):
            net=build(len(self.m['mu']))
            net.load_state_dict({k:torch.from_numpy(self.m[k][j]) for k in net.state_dict()})
            self.nets.append(net.eval())
    @torch.inference_mode()
    def infer(self,x,t):
        x=torch.from_numpy(((x-self.m['mu'])/self.m['sd']).clip(-5,5))
        t=torch.LongTensor(t)
        return torch.stack([hazards(net,x,t).softmax(1) for net in self.nets]).mean(0).numpy()
def integrate(model,q,k,w,prob):
    size=np.full(len(q),w);j0=W.index(w)
    shift=0.
    for j in range(j0,7):
        if j==j0:
            a=np.mean([model.prob(q,k,size,w+t) for t in (1,4,7,10,13)],axis=0)
            v=a
        else:v=model.prob(q,k,size,119 if j==6 else 38+15*j)
        shift=shift+prob[:,j]*v
    return a,shift,prob[:,j0],prob[:,6]
def train_duration():
    r=roster();z=load();xy=z['xy'];n=r.length.values
    temp=np.zeros((len(r),5))
    for ix in r.groupby(['ID1','ID2'],sort=False).indices.values():temp[ix]=vicinity(xy[ix,:31])
    win,idx=np.where(np.isfinite(z['feature'][:,:,0]))
    x=np.vstack([descriptors(xy[idx[win==j],:w],temp[idx[win==j]]) for j,w in enumerate(W)])
    end=np.where(n>=119,6,(n-31)//15)[idx]
    assert (win<=end).all() and end.max()==6
    pred=np.full((5,len(r),4),np.nan)
    records=[]
    for i,animal in enumerate(BOARS):
        test=r.ID1.values[idx]==animal;tr=~test&r.valid.values[idx]
        fitted=learn(x[tr],win[tr],end[tr])
        np.savez_compressed(MODEL/f'duration_{i}.npz',fold=i,**fitted)
        model=Duration(i);net=Expert(i)
        for j,w in enumerate(W):
            t=np.flatnonzero(test&(win==j));ids=idx[t]
            prob=model.infer(x[t],win[t])
            q,k=xyz(xy[ids,:w])
            pred[j,ids]=np.column_stack(integrate(net,q,k,w,prob))
            mask=r.valid.values[ids];e=end[t][mask]
            records.append(dict(held=animal,window=w,N=mask.sum(),actual=(e==j).mean(),est=prob[mask,j].mean(),
                    AUC_loss=roc_auc_score(e==j,prob[mask,j]),AUC_full=roc_auc_score(e==6,prob[mask,6])))
        print(animal,flush=True)
    np.savez_compressed(CACHE/'duration.npz',row=r.row,score=pred)
    write(pd.DataFrame(records),'中断风险预测.csv')
if __name__=='__main__':train_duration()