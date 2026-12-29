"""Candidate score paths and prespecified engineering comparisons at the same operating threshold."""
from replay14 import *

def context(group,values,weights):
    def others(v):return np.bincount(group,weights=v)[group]-v
    return (others(weights*values)+.75)/(others(weights)+5.)
def recalibrate(obs,aux,original,predict,raw,group):
    a,b,h,t=aux.T;single=obs['p'];lost=obs['lost'];w=obs['st']
    prior=context(group,raw,np.ones_like(raw))
    survival=context(group,raw,t*(~lost))
    combined=context(group,np.where(lost,a,b),np.ones_like(b))
    high=context(group,raw,~lost)
    gap=(119-w)/88.
    low=np.maximum(.04,raw*(1.-raw))
    log0=odds(original)
    def apply(k):
        return np.where(lost,original,expit(log0+k))
    yield 'base',original
    for mode,q in [('survive',survival),('away',high),('mix',combined)]:
        yield 'context_'+mode,apply(.35*gap*(odds(q)-odds(prior)))
    for name,k in [('conditional',b),('short',a),('long',obs['long']),('candidate',predict)]:
        yield name+'_prob',np.where(lost,original,.75*original+.25*k)
        yield name+'_residual',apply(k-single)
        yield name+'_log',apply(.2*(odds(k)-log0).clip(-2.5,2.5))
    yield 'direct',np.where(lost,original,predict)
    yield 'substitute',np.where(lost,original,score(dict(obs,long=predict),1.,aux,CONFIG))
    yield 'spatial',apply((b-single)*(1-t))
    yield 'confidence',apply((predict-single)*t)
    yield 'peer',apply((odds(prior)-odds(.15))*.12*gap)
    yield 'peer_less',apply((odds(.15)-odds(prior))*.12*gap)
    yield 'high_cover',apply((predict-single)*gap)
    yield 'low_cover',apply((predict-single)*(1.-gap))
    yield 'radial_context',apply((predict-single)+.35*gap*(odds(survival)-odds(prior)))
    yield 'weighted',apply((t*predict+(1-t)*b)-single)

def trials(names):
    pack=data_pack();r,z,scale,forecast,duration=pack;ev=Evaluation(r)
    d=get(POLICY)
    group=pd.factorize(pd.MultiIndex.from_frame(r[['ID1','ID2']]))[0]
    result=[]
    for name in names:
        scores=read_array(name,r);byfold=[]
        for j,rep in enumerate(d['rep']):
            obs,a,x=snap(pack,d,j);st=obs['st']
            v=aligned(scores,obs)
            raw=aligned(z['feature'][:,:,1],obs)
            for key,probs in recalibrate(obs,a,x,v,raw,group):
                row=dict(network=name,method=key,rep=rep)
                for k in ('main','valid'):
                    vals=ev.evaluate(probs,st,k,dict(**row,cohort=k),byfold)
                    row.update({k+'_'+col:vals[col] for col in ['AP','F1','FP','FN','Brier','MAE']})
                result.append(row)
        save(pd.DataFrame(byfold)[['method','rep','cohort','boar','AP','F1','FP','FN','Brier','MAE']],name+'_分猪.csv.gz')
        print(name,flush=True)
    save(pd.DataFrame(result),'_'.join(names)+'_候选.csv')
if __name__=='__main__':trials(sys.argv[1:] or ['radial'])