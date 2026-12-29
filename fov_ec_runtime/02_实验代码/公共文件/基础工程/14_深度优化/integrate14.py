"""Joint exploration strictly restricted to development orders."""
from mix14 import *
sys.path.insert(0,str(HOME/'短程'))
from short14 import Short14,combine
def short_bank(r):
    with np.load(HOME/'短程'/'scores.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        p=f['prob']
        assert p.shape==(4,len(r))
        return p
def short_score(v,obs):
    mask=obs['lost']
    out=np.zeros(len(mask))
    out[mask]=v[np.searchsorted(W,obs['st'][mask]),np.flatnonzero(mask)]
    return out
def inputs14(pack,policy,d,j,prob):
    obs,aux,orig=snap(pack,d,j)
    raw=aligned(pack[1]['feature'][:,:,1],obs)
    short=short_score(prob,obs)
    both=combine(orig,short,obs,pack[2])
    return obs,aux,orig,both,raw
def natural_signals(obs,aux,p0,raw,groups,net):
    a,b,h,t=aux.T
    s=obs['p'];st=obs['st'];lost=obs['lost']
    gap=(119-st)/88.
    peer=context(groups,raw,np.ones(len(s)))
    mix=context(groups,np.where(lost,a,b),np.ones(len(s)))
    supporting=context(groups,raw,~lost)
    concentration=odds(peer)-odds(.15)
    # Distinguish an active track that is likely to last from a blocked extension.
    d=dict(neutral=np.zeros(len(s)),peer=.12*gap*concentration,away=.35*gap*(odds(supporting)-odds(peer)),
           context=.35*gap*(odds(mix)-odds(peer)),end=(1.-t)*(b-s),
           tail=(1.-t)**2*(b-s),exit=h*(a-s),radial=(1.-gap)*(net-s),
           conditional=t*(net-s)+(1.-t)*(b-s),last=(st>=76)*(net-s),
           low=(.5-t).clip(min=0)*2.*(b-s),past=(1.-t)*(b-obs['long']),
           consensus=.5*(1.-t)*(b-a))
    return d
def profiles():
    yield 'plain',{}
    for key in ['peer','away','context','end','tail','exit','radial','conditional','last','low','past','consensus']:
        yield key,{key:1.}
    for k in ['end','tail','exit','low','past','radial','last','conditional']:
        yield 'peer_'+k,dict(peer=1.,**{k:1.})
    yield 'peer_context',dict(peer=1.,context=.5)
    yield 'peer_exit_last',dict(peer=1.,exit=1.,last=1.)
    yield 'peer_end_last',dict(peer=1.,end=1.,last=1.)
    yield 'early_aware',dict(peer=.5,end=1.,context=.25)
    yield 'light',dict(peer=.5,tail=1.)
    yield 'light_end',dict(peer=.5,end=1.)
    yield 'light_exit',dict(peer=.5,exit=1.)
    yield 'light_context',dict(peer=.5,context=.5)
    yield 'gentle',dict(peer=.5,tail=.5)
def apply_signals(p,lost,D,config):
    if not config:return p
    advance=sum(D[k]*v for k,v in config.items())
    return np.where(lost,p,expit(odds(p)+advance))
def load_dev(policy):
    return get(policy,'pair' if policy in ('quiet_step','safe_focus') else 'dev14')
def development(policies):
    pack=data_pack();r,z,scale,f,values=pack
    groups=pd.factorize(pd.MultiIndex.from_frame(r[['ID1','ID2']]))[0]
    scores=short_bank(r)
    motion=read_array('radial',r)
    ev=Evaluation(r);rows=[]
    for policy in policies:
        d=load_dev(policy)
        for j,rep in enumerate(d['rep']):
            obs,a,x,p,raw=inputs14(pack,policy,d,j,scores)
            net=aligned(motion,obs)
            signals=natural_signals(obs,a,p,raw,groups,net)
            for name,cfg in [('v13',None),*profiles()]:
                if cfg is None:pred=x
                else:pred=apply_signals(p,obs['lost'],signals,cfg)
                info=dict(policy=policy,method=name,rep=rep,**budget(d,j))
                info.update(compact(ev,obs['st'],pred));rows.append(info)
        print(policy,flush=True)
    save(pd.DataFrame(rows),'综合比较.csv')
if __name__=='__main__':
    replay14(['soft55_25'],DEV,'dev14')
    development(['mass_local','safe','safe_focus','quiet_step','soft55_25'])