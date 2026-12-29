"""Causal replay. Each observation query is restricted to a purchased window."""
from frozen import *
from enhanced.delayed import Select,field,dual_prior,odds,Residual,get_reference
from enhanced.interruption import Interruption
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score
sys.path.append(str(HERE/'调度研究'))
from adaptive import Adaptive
from priority import Informed,VARIANTS
from time import perf_counter
DEV=(-1,-2,*range(24))
NEW=tuple(range(5000,5096))
def choose(policy,i):
    ref=get_reference(i)
    if policy in VARIANTS:return Informed(ref,policy,i)
    return Select(ref) if policy=='Delayed' else Adaptive(ref,policy,fold=i)
def acquire(groups,feature,ref,rep,aux=None):
    session=ref
    order=np.arange(len(groups))
    if rep==-2:order=order[::-1]
    if rep>=0:order=np.random.default_rng(4097+rep).permutation(order)
    stop=np.zeros(feature.shape[1],dtype='int16')
    lost=np.zeros(len(stop),bool)
    count=charge=cost=0;logs=[]
    for pos,vid in enumerate(order):
        name,ix=groups[vid]
        session.start(len(ix));count+=len(ix)
        active=ix;paid=31*len(ix)
        for j,w in enumerate(W):
            p=feature[j,active]
            reached=np.isfinite(p)
            lost[active[~reached]]=True
            active=active[reached]
            if not len(active):
                session.finish()
                break
            stop[active]=w
            if isinstance(session,Informed):session.current_data=aux[j,active]
            active=active[session.select(w,p[reached])]
            if not len(active):break
            paid+=15*len(active)
        assert not session.open and paid==stop[ix].sum()+15*lost[ix].sum()
        cost+=w;charge+=paid
        assert 61*(pos+1)-cost==15*session.bank[0]>=0
        assert 61*count-charge==15*session.bank[1]>=0
        logs.append((pos,name,len(ix),w,paid,int(lost[ix].sum()),*session.bank))
    assert np.isin(stop,W).all()
    return stop,lost,cost,charge,logs

def core_parts(r,z,fold,ix,model,st,ls,cache):
    # Deduplicate the same field observation across permutations. The cache is never used by the selector.
    a=model.base
    video=r.ID2.to_numpy()[ix]
    _,ids=np.unique(video,return_inverse=True)
    n=len(ix);pairs=np.arange(n)
    p=np.empty(st.shape);other=np.empty(st.shape)
    ft=z['feature'][:,ix]
    for j,stop in enumerate(st):
        t=np.searchsorted(W,stop)
        p[j]=field.terminal(ft[t,pairs,1],stop,ids,a.time.ctx)
        other[j]=field.terminal(ft[t,pairs,2],stop,ids,a.specialist.ctx)
    ss=st.ravel();jj=np.searchsorted(W,ss);vv=np.tile(pairs,len(st))
    # ExtraTrees evaluates the last column in float32. Cache the residual using that exact input.
    s=odds(p.ravel())
    keys=(vv*5+jj).astype('uint64')<<32 | s.astype('f').view('uint32').astype('uint64')
    uk,first,back=np.unique(keys,return_index=True,return_inverse=True)
    need=np.fromiter((i for i,k in enumerate(uk) if k not in cache),int)
    for piece in np.array_split(need,1+len(need)//3000):
        if not len(piece):continue
        k=first[piece]
        x=np.column_stack([z['motion'][jj[k],ix[vv[k]]],ss[k],s[k]])
        updates=model.extra.predict(x).clip(-1.25,1.25)
        cache.update(zip(uk[piece],updates))
    d=np.fromiter((cache[k] for k in uk),float)
    q=expit(s+d[back]).reshape(st.shape)
    shift=ft[jj,vv,3].reshape(st.shape)
    dual=dual_prior(q,other,shift,ls)
    assert np.array_equal(dual[~ls],q[~ls])
    logits=z['expert'][jj[ls.ravel()],ix[vv[ls.ravel()]]]
    final=a.residual.combine(logits,ls.ravel(),dual.ravel(),a.cut)
    return final.reshape(st.shape),q,dual
def replay(policies,reps=DEV,tag='dev'):
    start=perf_counter()
    r=roster();z=load();a={}
    shape=(len(reps),len(r))
    for policy in policies:
        a[policy]=dict(rep=np.array(reps),row=r.row.values,stop=np.empty(shape,'int16'),lost=np.empty(shape,bool),
            field=np.zeros((len(reps),5),int),reserved=np.zeros((len(reps),5),int),
            core=np.empty(shape),dual=np.empty(shape),final=np.empty(shape))
    ledgers=[]
    if any(policy in VARIANTS for policy in policies):
        with np.load(CACHE/"duration.npz") as f:
            np.testing.assert_array_equal(f["row"],r.row)
            features=f["score"]
    else:features=None
    for i,boar in enumerate(BOARS):
        ix=np.flatnonzero(r.ID1==boar);groups=list(r.iloc[ix].reset_index(drop=True).groupby('ID2',sort=False).indices.items())
        aux=None if features is None else features[:,ix]
        v=z['feature'][:,ix,1]
        m=DelayedExtra(i);memo={}
        for policy,d in a.items():
            for j,rep in enumerate(reps):
                st,ls,cap,paid,logs=acquire(groups,v,choose(policy,i),rep,aux)
                assert (st<=r.length.values[ix]).all() and not ls[r.main.values[ix]].any()
                d['stop'][j,ix]=st;d['lost'][j,ix]=ls
                d['field'][j,i]=cap;d['reserved'][j,i]=paid
                ledgers.extend([(policy,rep,boar,*t) for t in logs])
            final,q,dual=core_parts(r,z,i,ix,m,d['stop'][:,ix],d['lost'][:,ix],memo)
            d['final'][:,ix]=final;d['core'][:,ix]=q;d['dual'][:,ix]=dual
        print(tag,boar,len(memo),round(perf_counter()-start,2),flush=True)
    if tag=='dev' and 'Delayed' in a:
        with np.load(DETAIL/'Delayed'/'paired.npz') as f:
            d=a['Delayed']
            for k in ['stop','lost','rep','row']:np.testing.assert_array_equal(d[k],f[k])
            np.testing.assert_allclose(d['final'],f['scores'],atol=1.e-6,rtol=0)
            np.testing.assert_array_equal(d['final']>=f['cut'],f['scores']>=f['cut'])
            np.testing.assert_allclose(d['core'][0],r.none,atol=1e-6,rtol=0)
    write(pd.DataFrame(ledgers,columns=['policy','rep','boar','pos','video','n','field','reserved','lost','field_credit','track_credit']),tag+'_预算账本.csv.gz')
    for k,d in a.items():np.savez_compressed(CACHE/f'{tag}_{k}.npz',**d)

def read(policy,tag='dev'):
    with np.load(CACHE/f'{tag}_{policy}.npz') as f:d=dict(f)
    return d
class Evaluation:
    def __init__(self,r):
        self.r=r;self.y=r.y.values;self.c=r.cut.values
        self.groups={}
        for group,mask in [('main',r.main),('valid',r.valid),('short',r.valid&(r.length<61))]:
            for i,a in enumerate(BOARS):
                ix=np.flatnonzero(mask&(r.ID1==a));y=self.y[ix]
                _,vid=np.unique(r.ID2.values[ix],return_inverse=True)
                self.groups[group,i]=ix,vid,np.bincount(vid),y,int(y.sum())
    def evaluate(self,p,stop,cohort,info=None,extra=None):
        rows=[]
        for i,animal in enumerate(BOARS):
            ix,vid,n,y,pos=self.groups[cohort,i]
            score=p[ix];pred=score>=self.c[ix];tp=np.count_nonzero(y&pred)
            fp=np.count_nonzero(~y&pred);fn=pos-tp
            # Non-interpolated AP including tied probabilities.
            order=np.argsort(-score,kind='stable')
            v=score[order]
            loc=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(v)-1]
            cumulative=np.cumsum(y[order])[loc]
            ap=(np.diff(cumulative,prepend=0)*(cumulative/(1.+loc))).sum()/pos
            err=np.abs(np.bincount(vid,weights=pred.astype(float)-y))/n
            rows.append(dict(boar=animal,AP=ap,F1=2*tp/(2*tp+fp+fn),Brier=np.mean((score-y)**2),FP=fp,FN=fn,
                 N=len(y),positive=pos,MAE=100*err.mean(),videos=len(err),Scored=stop[ix].mean()))
            if info is not None:extra.append(dict(**info,**rows[-1]))
        s={k:sum(row[k] for row in rows) for k in ('FP','FN','N','positive','videos')}
        for k in ('AP','F1','Brier'):s[k]=sum(row[k] for row in rows)/5
        s['Scored']=sum(row['N']*row['Scored'] for row in rows)/s['N']
        s['MAE']=sum(row['videos']*row['MAE'] for row in rows)/s['videos']
        return s
def budget(d,j):
    return dict(Field=d['field'][j].sum()/275,Reserved=d['reserved'][j].sum()/20121)
if __name__=='__main__':replay(['Delayed','mass_local','mass_early'])
