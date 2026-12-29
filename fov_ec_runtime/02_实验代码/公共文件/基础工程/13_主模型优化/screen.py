"""Exploratory interventions with fixed base weights and threshold. Every candidate retained."""
from replay13 import *
def near_scores(z,index,stop):
    j=np.searchsorted(W,stop)
    # Existing interruption head is evaluated hypothetically on every completed prefix below 91.
    use=stop<91
    e=np.zeros(len(stop))
    e[use]=z['expert'][j[use],index[use]]
    return e
def extract(r,z,d,j,forecast):
    st=d['stop'][j];idx=np.arange(len(st))
    window=np.searchsorted(W,st)
    e=near_scores(z,idx,st)
    a=forecast[window,idx]
    return dict(p=d['final'][j],core=d['core'][j],dual=d['dual'][j],lost=d['lost'][j],
            cut=r.cut.values,st=st,e=e,short=a[:,0],long=a[:,1],mixture=a[:,2])
def methods(obs,scale):
    p=obs['p'];q=obs['core'];d=obs['dual'];lost=obs['lost']
    use=obs['st']<91
    c=odds(obs['cut']);s=odds(p)
    margin=np.tanh(abs(s-c))
    e=obs['e'];a=obs['short'];b=obs['long'];mix=obs['mixture']
    yield 'control',p
    yield 'existing_guard',np.where(use,expit(s-.5*(1-expit(e))*margin),p)
    yield 'existing_shift',np.where(use,expit(s+.25*(expit(e)-p)),p)
    yield 'elapsed_guard',np.where(use,expit(s-.5*(1-a)*margin),p)
    yield 'elapsed_shift',np.where(use,expit(s+.25*(a-p)),p)
    for w in (.5,1.):
        for name,signal in [('conditional',mix-b),('mixture',mix-p),('horizon',b-p)]:
            yield f'{name}_{w}',np.where(lost,p,expit(s+w*signal))
        yield f'mixture_prob_{w}',np.where(lost,p,(1-w)*p+w*mix)
        yield f'horizon_prob_{w}',np.where(lost,p,(1-w)*p+w*b)
    yield 'raw_near',np.where(lost,a,p)
    for w in (0.,.5,1.):
        u=(1.-w)*e+w*odds(a)
        anchored=np.where(u<0,u*scale,u)
        for rate in (.75,1.):
            out=expit((1.-rate)*odds(d)+rate*anchored)
            yield f'near_{w}_weight_{rate}',np.where(lost,out,p)
        yield f'unscaled_{w}',np.where(lost,expit(.25*odds(d)+.75*u),p)
def slopes(r):
    scales=np.array([Interruption(i).anchor for i in range(5)])
    return (odds(r.cut.values)/odds(scales[pd.Categorical(r.ID1,categories=BOARS).codes])).clip(.3,1.25)
def run():
    r=roster();z=load();e=Evaluation(r);d=read('Delayed')
    with np.load(CACHE/'elapsed.npz') as f:
        assert np.array_equal(f['row'],r.row)
        forecast=f['score']
    scale=slopes(r);rows=[];fold=[]
    for j,rep in enumerate(d['rep']):
        obs=extract(r,z,d,j,forecast)
        for name,p in methods(obs,scale):
            if name=='near_0.0_weight_0.75':np.testing.assert_allclose(p,obs['p'],atol=1.e-7)
            row=dict(method=name,rep=rep)
            for cohort in ('main','valid','short'):
                s=e.evaluate(p,obs['st'],cohort,dict(**row,cohort=cohort),fold)
                row.update({cohort+'_'+k:s[k] for k in ['AP','F1','FP','FN','Brier','MAE']})
            rows.append(row)
    df=pd.DataFrame(rows)
    save_names=['main_AP','main_F1','main_FP','main_FN','valid_AP','valid_F1','valid_FP','valid_FN','short_AP','short_F1']
    print(df[df.rep==-1][['method']+save_names].round(6).to_string(index=False))
    print(df[df.rep>=0].groupby('method')[save_names].mean().round(6).to_string())
    write(df,'终判初筛.csv');write(pd.DataFrame(fold)[['method','rep','cohort','boar','AP','F1','FP','FN','MAE','Brier']],'终判初筛逐猪.csv')
if __name__=='__main__':run()
