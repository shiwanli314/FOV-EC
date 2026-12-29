"""Versioned paired acquisition. No interaction with the original artifact writers."""
from base14 import *
sys.path.insert(0,str(HOME/'调度'))
from policy14 import choose14
from balance import PricePolicy,PRICES
def selector(label,fold):
    if label in PRICES:return PricePolicy(get_reference(fold),label)
    return choose(label,fold) if label in ('Delayed','mass_local') else choose14(label,fold)
FRESH=tuple(range(14000,14192))
STRESS=(-11,-12,-13,-14)
def arranged(groups,sub,rep):
    if rep not in STRESS:return groups,rep
    def key(entry):
        video,ix=entry
        if rep in (-11,-12):return len(ix)
        values=sub.iloc[ix].ID3.unique()
        assert len(values)==1
        return {'0':0,'10n':10,'100n':100,'1u':1000}[str(values[0])]
    return sorted(groups,key=key,reverse=rep in (-12,-14)),-1
def replay14(policies,reps=DEV,tag='dev14'):
    start=perf_counter()
    r=roster();z=load();a={}
    shape=(len(reps),len(r))
    for policy in policies:
        a[policy]=dict(rep=np.array(reps),row=r.row.values,stop=np.empty(shape,'int16'),lost=np.empty(shape,bool),
            field=np.zeros((len(reps),5),int),reserved=np.zeros((len(reps),5),int),
            core=np.empty(shape),dual=np.empty(shape),final=np.empty(shape))
    ledgers=[]
    features=None
    for i,boar in enumerate(BOARS):
        ix=np.flatnonzero(r.ID1==boar);groups=list(r.iloc[ix].reset_index(drop=True).groupby('ID2',sort=False).indices.items())
        aux=None if features is None else features[:,ix]
        v=z['feature'][:,ix,1]
        m=DelayedExtra(i);memo={}
        for policy,d in a.items():
            for j,rep in enumerate(reps):
                tasks,run=arranged(groups,r.iloc[ix],rep)
                st,ls,cap,paid,logs=acquire(tasks,v,selector(policy,i),run,aux)
                assert (st<=r.length.values[ix]).all() and not ls[r.main.values[ix]].any()
                d['stop'][j,ix]=st;d['lost'][j,ix]=ls
                d['field'][j,i]=cap;d['reserved'][j,i]=paid
                ledgers.extend([(policy,rep,boar,*t) for t in logs])
            final,q,dual=core_parts(r,z,i,ix,m,d['stop'][:,ix],d['lost'][:,ix],memo)
            d['final'][:,ix]=final;d['core'][:,ix]=q;d['dual'][:,ix]=dual
        print(tag,boar,len(memo),round(perf_counter()-start,2),flush=True)

    df=pd.DataFrame(ledgers,columns=['policy','rep','boar','pos','video','n','field','reserved','lost','field_credit','track_credit'])
    assert (df.groupby(['rep','boar','pos']).video.nunique()==1).all()
    assert len(df)==len(reps)*275*len(policies)
    save(df,f'{tag}_预算.csv.gz')
    for label,d in a.items():
        np.savez_compressed(C14/f'{tag}_{label}.npz',**d)
def get(label,tag='dev14'):
    if tag=='dev14' and label in ('Delayed','mass_local'):return read(label)
    with np.load(C14/f'{tag}_{label}.npz') as f:return dict(f)
def read_array(name,r):
    with np.load(C14/(name+'.npz')) as f:
        np.testing.assert_array_equal(f['row'],r.row)
        return f['score']
def aligned(s,obs):
    return s[np.searchsorted(W,obs['st']),np.arange(len(obs['st']))]
