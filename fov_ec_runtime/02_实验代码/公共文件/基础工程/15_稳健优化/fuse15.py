"""Final development table. More aggressive score changes are kept as alternatives."""
from multi15 import *
LIMIT='upper_limit'
WIDE='guarded_wide'
def design_updates(obs,aux,sig,raw,extra):
    m=extra[:,0]
    gap=np.maximum(.001,np.broadcast_to(obs['cut'],m.shape))
    t=aux[:,3]
    before=obs['p']
    sig['eligible']=(1.-t)**2*(m-before)
    sig['neg']=np.where(m<gap/3,np.clip(odds(m)-odds(before),-1.,0.),0.)*(1.-t)**2
    sig['delta_end']=sig['mom']+sig['eligible']
    sig['soft_neg']=sig['neg']*.5
    sig['stability']=sig['mom']*(1.-aux[:,2])
    return sig
def final_options():
    lib=dict(configurations())
    opts={k:lib[k] for k in ['base','mom_taper','mom_rel','both_rel','half_rel','entry_rel','pulse','weak','coupled_slow_shift','coupled_expiring']}
    for name,cfg in [('trend',dict(mom=1.)),('partial',dict(mom=.5,early=.5)),('trust',dict(stability=1.))]:
        for move,key in [('low','soft_neg'),('mild','eligible')]:
            opts[name+'_'+move]=dict(taper={**cfg,key:1.},guard={'rel':1.})
    opts['efficiency']=dict(taper={'mom':1.,'early':.25},guard={'early':.5,'rel':1.})
    opts['risk_trend']=dict(taper={'mom':1.,'rel':.25},guard={'eligible':1.})
    opts['hybrid']=dict(taper={'mom':1.,'expiring':.5},guard={'rel':1.})
    opts['wide_trend']=dict(taper={'mom':1.,'early':.5},guard={'slow_shift':1.})
    opts['entry_risk']=dict(taper={'early':.5},guard={'slow_shift':1.})
    return opts
def final_screen():
    pack,ids,sh,ev=load15();r,z,scale=pack[:3];joint=joint_cache(r);snew=extra15(r)
    dat=simulate(pack,[LIMIT,WIDE],PILOT,'finaldev')
    records=[]
    for policy,d in dat.items():
        for j,rep in enumerate(PILOT):
            obs,aux,v14,sig=bank_signals(pack,d,j,ids,sh,joint)
            raw=aligned(z['feature'],obs)
            p=interrupt(obs,aux,v14,scale,snew)
            extended(obs,aux,sig,p,raw[:,1],raw[:,2],raw[:,0])
            design_updates(obs,aux,sig,raw,aligned(joint,obs))
            for variant,opt in [('old',None),*final_options().items()]:
                v=v14 if opt is None else revise(p,obs,sig,opt)
                records.append(stats_one(ev,obs['st'],v,dict(policy=policy,name=variant,rep=rep,**budget(d,j))))
    put(pd.DataFrame(records),'定案筛查.csv')
if __name__=='__main__':final_screen()