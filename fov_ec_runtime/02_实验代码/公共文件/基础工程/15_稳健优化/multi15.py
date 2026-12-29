from correct15 import *
from sim15 import *
sys.path.insert(0,str(H15/'中断'))
from short15 import Short15,combine15
def extra15(r):
    with np.load(H15/'中断'/'scores.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        return f['prob']
def interrupt(obs,aux,old,scale,short,rank=True):
    h=obs['lost'];extra=np.zeros((len(old),4))
    extra[h]=short[np.searchsorted(W,obs['st'][h]),np.flatnonzero(h)]
    return combine15(old,obs,aux,scale,extra,rank)
def extended(obs,aux,sig,p,raw,alt,orig):
    t=aux[:,3];h=aux[:,2]
    a=obs['p']
    sig['mild']=sig['mom']*(obs['st']<=61)
    sig['recent']=sig['mom']*(obs['st']>=61)
    sig['fused']=.5*(orig-a)
    sig['rescue']=.5*(alt-a)
    sig['branches']=.5*((orig+alt)/2.-a)
    sig['correction']=.6*(orig-raw)
    sig['risk_rel']=sig['rel']*(1.-t)
    if 'joint' in sig:
        sig['expiring']=sig['joint']*(1.-t)**2
        sig['exposed']=sig['joint']*h
        sig['unsteady']=sig['switch']*(1.-t)
        sig['slow_shift']=sig['joint']*(1.-t)
    return sig
def configurations():
    lib=library()
    controls=['base','mom_rel','mom_taper','entry_rel','both_rel','half_rel','mom_joint','half_joint','paired']
    yield from [(k,lib[k]) for k in controls]
    for k in ['mild','recent','fused','rescue','branches','correction','expiring','exposed','unsteady']:
        yield k,dict(taper={k:1.},guard={'rel':1.})
    for k in ['target','expiring','slow_shift','switch','rescue','fused','risk_rel','exposed']:
        yield 'coupled_'+k,dict(taper={'mom':1.},guard={k:1.,'rel':.5})
    yield 'both_low',dict(taper={'early':.25,'mom':1.},guard={'rel':1.})
    yield 'pulse',dict(taper={'early':.5,'mom':.5},guard={'expiring':1.,'rel':.5})
    yield 'current',dict(taper={'early':.5,'recent':1.},guard={'rel':1.})
    yield 'mild_peer',dict(taper={'early':.5,'mild':1.},guard={'rel':1.})
    yield 'weak',dict(taper={'early':.5,'mom':.5,'expiring':1.},guard={'rel':1.})
def explore():
    pack,ids,sh,ev=load15();r,z,scale=pack[:3]
    joint=joint_cache(r);snew=extra15(r)
    records=[]
    for name in [BASIC,MAIN]:
        d=saved(name)
        for j,rep in enumerate(PILOT):
            obs,aux,v14,sig=bank_signals(pack,d,j,ids,sh,joint)
            raw=aligned(z['feature'],obs)
            p=interrupt(obs,aux,v14,scale,snew)
            extended(obs,aux,sig,p,raw[:,1],raw[:,2],raw[:,0])
            for variant,opt in [('old',None),*configurations()]:
                v=v14 if opt is None else revise(p,obs,sig,opt)
                records.append(stats_one(ev,obs['st'],v,dict(policy=name,name=variant,rep=rep,**budget(d,j))))
        print(name,flush=True)
    put(pd.DataFrame(records),'组合开发.csv')
if __name__=='__main__':explore()