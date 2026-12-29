"""Only score an observed disappearance after an attempted, fully billed extension.
Resolution 15 = old info, 5 = latest 5-point subwindow, 1 = last received position.
Here the end event is simulated by the first missing packet; chronology is rechecked live.
"""
from origin16 import *
import torch
from features14 import features
from mix15 import values,Model
torch.set_num_threads(1)
def raw_features(x):
    q,k,ext,rad=features(x)
    return [q,k,ext,rad,pixel(x)]
def feature_batch(x,n):
    # x is padded. Never gather beyond the currently visible prefix.
    ids=[];parts=[]
    for t in np.unique(n):
        rows=np.flatnonzero(n==t)
        for ix in np.array_split(rows,1+len(rows)//512):
            obs=x[ix,:int(t)]
            assert np.isfinite(obs).all()
            ids.append(ix);parts.append(raw_features(obs))
    back=np.argsort(np.concatenate(ids))
    return [np.concatenate(v,axis=0)[back] for v in zip(*parts)]
class ConditionalEnd:
    def __init__(self,i):
        with np.load(H15/'中断'/f'mix_{i}.npz') as f:
            assert int(f['fold'])==i
            self.net=Model(dict(f))
    @torch.inference_mode()
    def logits(self,features,n):
        q,k,ext,rad,px=features
        m=self.net.m
        x,a=values(q,k,n,ext,rad,px,m)
        tx=torch.from_numpy(np.clip((x-m['mean'])/m['stdev'],-5,5))
        args=[tx,torch.from_numpy(a),torch.from_numpy(rad)]
        logits=[];mass=[]
        for net in self.net.nets:
            u,v,*_=net(*args)
            logits.append(torch.sigmoid(u).numpy());mass.append(v.numpy())
        return np.array(logits),np.array(mass)
    def score(self,features,n,step,dt=None):
        # dt is used only for the isolated timing-only comparator.
        prob,mass=self.logits(features,n)
        who=np.arange(len(n))
        if dt is None:dt=np.zeros(len(n),int)
        slot=dt[:,None]+np.arange(step)
        prob=prob[:,who[:,None],slot];mass=mass[:,who[:,None],slot]
        w=np.exp(mass-mass.max(axis=2,keepdims=True))
        return ((prob*w).sum(2)/w.sum(2)).mean(0)
def rule(q,k,w):
    v,a,p=q[:,:3].T
    r=k[:,0]*76.8/(w-12)
    # Signed margin is used only as a ranking variable. The native cutoff is zero.
    return np.minimum.reduce([v/97-1.,a/3.5-1.,1.-r/(v.clip(1)*.32),1.-p/(v.clip(1)*.71)])
def buffer_size(xy):
    # For a track still active at the previous checkpoint, a missing packet is observed
    # only inside an extension which has already been requested.
    seen=np.isfinite(xy[:,:,0])
    count=seen.sum(1)
    assert np.array_equal(seen,np.arange(xy.shape[1])[None,:]<count[:,None])
    return count
def make():
    r=roster();z=load();xy=z['xy']
    n=buffer_size(xy);keep=n<91
    # Optional outcomes are cached for each possible failure, and accessed only through a paid flag.
    scores={};logs=[]
    for i,animal in enumerate(BOARS):
        ix=np.flatnonzero((r.ID1.values==animal)&keep)
        last=31+15*((n[ix]-31)//15)
        delta=n[ix]-last
        assert ((delta>=0)&(delta<15)).all()
        model=ConditionalEnd(i)
        def store(key,values):
            if key not in scores:scores[key]=np.full(len(r),np.nan)
            scores[key][ix]=values
        for step in [15,5,3,1]:
            size=last+(delta//step)*step
            cov=feature_batch(xy[ix],size)
            p=model.score(cov,size,step)
            store(f'b{step}',p)
            store(f'raw{step}',rule(cov[0],cov[1],size))
            if step==15:
                store('timing',model.score(cov,last,1,delta))
                for s in [5,3]:store('timing'+str(s),model.score(cov,last,s,(delta//s)*s))
            if step==1:
                q=cov[0].copy()
                q[:,:3]=apply_pixel(q,cov[-1],model.net.m)
                store('residual',rule(q,cov[1],size))
            logs.append(dict(fold=animal,step=step,available=len(ix),size=size.mean(),improvement=(size-last).mean()))
        print(animal,len(ix),flush=True)
    np.savez_compressed(C16/'received.npz',row=r.row.values,n=n,**scores)
    export(pd.DataFrame(logs),'可用尾段.csv')
def receive(r):
    with np.load(C16/'received.npz') as f:tab=dict(f)
    np.testing.assert_array_equal(tab['row'],r.row)
    return tab
def delta_inputs(obs,tab):
    h=obs['lost'];st=obs['st'][h];n=tab['n'][h]
    assert ((st<=n)&(n<st+15)&(n<91)).all()
    return n-st
def error_mix(old,x,cut,mode):
    # Same q10 as v15. Score calibration is applied to corrected probabilities only.
    if mode=='direct':return x
    if mode=='mean':return .5*(x+old)
    if mode=='log':return expit(.75*odds(x)+.25*odds(old))
    if mode=='upper':return expit(odds(x)+.5)
    if mode=='safety':return expit(odds(x)+1.)
    if mode=='anchor':
        m=odds(x)
        return expit(np.where(m<0,m*.70,m))
    if mode=='consensus':return expit(.75*odds(x)+.25*odds(old)+.5)
    if mode=='safe_log':return expit(.75*odds(x)+.25*odds(old)+1.)
    raise KeyError(mode)
def variants(old,obs,tab):
    h=obs['lost'];delta=delta_inputs(obs,tab)
    def put(x):
        q=old.copy();q[h]=x;return q
    yield 'v15',old
    for key in ('timing5','timing3','timing','b15','b5','b3','b1'):
        x=tab[key][h]
        for option in (['direct','log','anchor','consensus','safe_log','mean','upper','safety'] if key.startswith('b') else ['log','direct']):
            yield key+'_'+option,put(error_mix(old[h],x,obs['cut'][h],option))
    for key in ('raw1','residual','raw15','raw5'):
        # For comparability map a raw-rule margin onto distances from the fold-specific operating point.
        yield key,put(expit(odds(obs['cut'][h])+40*tab[key][h]))
def pilot():
    bank=pack16();ev=bank[3];r=bank[0][0];tab=receive(r)
    d=v15data();rows=[];short=[]
    for j,rep in enumerate(PILOT):
        obs,aux,p=base_results(bank,d,j)
        for name,x in variants(p,obs,tab):
            row=dict(name=name,rep=rep)
            for k in ['valid','short']:
                vals=ev.evaluate(x,obs['st'],k)
                row.update({k+'_'+a:vals[a] for a in ('AP','F1','FP','FN','Brier','MAE')})
            rows.append(row)
    export(pd.DataFrame(rows),'缓冲区开发.csv')
if __name__=='__main__':make();pilot()