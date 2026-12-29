"""Adjust the voluntary terminal score using information at earlier bought windows."""
from common15 import *
def signals(obs,aux,raw,ids,initial,previous,model=None):
    j=obs['st'];low=obs['p']
    a,b,h,t=aux.T
    delta=np.tanh(.5*(odds(raw).clip(-5,5)-odds(previous).clip(-5,5)))*(j>31)
    gap=(119-j)/88.
    weights=np.ones(len(j))
    early=.1*gap*(odds(context(ids,initial,weights))-odds(.15))
    relative=.45*(t-context(ids,t,weights))
    out=dict(early=early,mom=.18*delta,rel=relative,late=.1*gap*(odds(context(ids,raw,weights))-odds(.15)),
           bias=.35*(t-.5),risk=h*(a-low),shift=.5*(b-low))
    if model is not None:
        p,full,near,drop,live=model.T
        out.update(joint=p-low,target=full-low,prior=drop*(near-low),switch=p-b,
             coef=(live-t)*(obs['long']-b),hazard=(drop-h)*(a-low),new_rel=.45*(live-context(ids,live,weights)))
    return out
def library():
    opts={'base':{},'moment':{'mom':1},'entry':{'early':1}}
    for name in ['joint','target','prior','switch','coef','hazard','new_rel','rel']:
        opts[name]={name:1}
        opts['anchor_'+name]={'guard':{name:1}}
    for key,p in [('mom',dict(mom=1.)),('entry',dict(early=1.)),('both',dict(mom=1.,early=.5)),('half',dict(mom=.5,early=.5))]:
        opts[key+'_taper']=dict(taper=p)
        for name in ['rel','joint','target','new_rel','switch','shift']:
            opts[key+'_'+name]=dict(taper=p,guard={name:1.})
    opts['joint_context']=dict(joint=.5,early=.5)
    opts['paired']=dict(taper={'mom':1.},guard={'rel':1.,'joint':.5})
    opts['paired_shift']=dict(taper={'mom':1.,'early':.5},guard={'rel':1.,'shift':.5})
    opts['moment_context']=dict(mom=1.,early=.5)
    opts['relative_momentum']=dict(mom=1.,rel=.25)
    return opts
def revise(old,obs,d,option):
    if not option:return old
    s=odds(old);u=odds(obs['cut'])
    def term(opt):return sum(v*d[key] for key,v in opt.items())
    t=term({k:v for k,v in option.items() if k not in ['taper','guard']})
    if 'taper' in option:t=t+term(option['taper'])/(1+(s-u)**2)
    z=s+t
    if 'guard' in option:
        y=z+np.tanh(abs(z-u))*np.clip(term(option['guard']),-.85,.85)
        assert np.array_equal(y>=u,z>=u)
        z=y
    return np.where(obs['lost'],old,expit(z))
def joint_cache(r):
    with np.load(C15/'joint.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        return f['prob']
def bank_signals(pack,d,j,ids,sh,network=None):
    obs,aux,p,raw=original14(pack,d,j,ids,sh)
    history=pack[1]['feature'][:,:,1]
    prev=history[(np.searchsorted(W,obs['st'])-1).clip(min=0),np.arange(len(raw))]
    extra=None if network is None else aligned(network,obs)
    return obs,aux,p,signals(obs,aux,raw,ids,history[0],prev,extra)
def compare():
    pack,ids,sh,ev=load15();r=pack[0];d=v14_dev();net=joint_cache(r);rows=[]
    for j,rep in enumerate(d['rep']):
        obs,aux,p,sig=bank_signals(pack,d,j,ids,sh,net)
        for name,opt in library().items():
            prob=revise(p,obs,sig,opt)
            rows.append(stats_one(ev,obs['st'],prob,dict(rep=rep,name=name)))
    put(pd.DataFrame(rows),'条件终判.csv')
if __name__=='__main__':compare()