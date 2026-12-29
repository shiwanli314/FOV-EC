"""Simulate the two budget ledgers from only purchased window scores."""
from common15 import *
sys.path.insert(0,str(H15/'调度'))
from policy15 import choose15
BASIC='upward_full'
VAR=('either','history','rebound','agreement','boost','evidence','cutback','levels')
def selector15(label,i):
    if label in ['Delayed',POLICY,MAIN]:return selector(label,i)
    return choose15(BASIC if label in VAR else label,i)
def pick(session,label,w,visible,earlier):
    if label not in VAR or w==91:return session.select(w,visible[:,1])
    j=W.index(w)
    p=visible[:,1]
    # Temporarily override the keep mask to rank candidates with the unchanged field policy.
    old=session.floors;ceil=session.ceilings
    session.floors=(0.,)*4;session.ceilings=(1.,)*4
    ranked=session.select(w,p)
    session.floors=old;session.ceilings=ceil
    if not len(ranked):return ranked
    pv=earlier if w>31 else visible[:,0]
    alt=np.sqrt(visible[:,0]*visible[:,2])
    rel=(p.sum()+1.)/((len(p)+10.)*.15)
    floor=old[j]*(1.+session.quiet*max(0.,1.-rel) if j==0 else 1.)
    if label=='either':v=np.maximum(p,pv)
    elif label=='history':v=np.sqrt(p*pv)
    elif label=='rebound':v=np.maximum(p,pv) if w>31 else p
    elif label=='agreement':v=np.maximum(p,alt)
    elif label=='boost':v=np.maximum(p,alt) if w==31 else p
    elif label=='evidence':
        v=np.maximum(p,np.sqrt(p*alt)) if w==31 else np.maximum(p,pv)
    elif label=='cutback':
        v=np.sqrt(p*alt) if w==31 else np.minimum(p*1.5,np.maximum(p,pv))
    elif label=='levels':
        v=np.sqrt(p*pv) if w>31 else np.maximum(p,visible[:,0])
    else:raise ValueError(label)
    accepted=ranked[(v[ranked]>=floor)&(p[ranked]<=ceil[j])]
    session.current[1]+=len(ranked)-len(accepted)
    if not len(accepted):
        session.current[0]+=1
        session.finish()
    return accepted
def scenario(groups,sub,rep):
    if rep<26000:return arranged(groups,sub,rep)
    kind=(rep-26000)//16
    rng=np.random.default_rng(4097+rep)
    if kind in (0,1):
        order=np.argsort([len(g) for k,g in groups],kind='stable')
        blocks=np.array_split(order,4)
    elif kind in (2,3):
        code=np.array([str(sub.iloc[g[0]].ID3) for v,g in groups])
        blocks=[np.flatnonzero(code==k) for k in ['0','10n','100n','1u']]
        assert sum(map(len,blocks))==len(groups)
    else:raise ValueError(rep)
    if kind in (1,3):blocks=blocks[::-1]
    order=np.concatenate([rng.permutation(v) for v in blocks])
    return [groups[i] for i in order],-1
def obtain(groups,sub,v,name,fold,rep):
    s=selector15(name,fold)
    groups,code=scenario(groups,sub,rep)
    order=np.arange(len(groups))
    if code==-2:order=order[::-1]
    if code>=0:order=np.random.default_rng(4097+code).permutation(order)
    stop=np.zeros(len(sub),dtype=np.int16);lost=np.zeros(len(sub),bool)
    logs=[];field_cost=track_cost=count=0
    for pos,id0 in enumerate(order):
        video,ix=groups[id0];n=len(ix);s.start(n);count+=n
        paid=31*n
        active=ix
        for j,w in enumerate(W):
            reached=np.isfinite(v[j,active,1])
            lost[active[~reached]]=True
            active=active[reached]
            if not len(active):
                s.finish();break
            stop[active]=w
            active=active[pick(s,name,w,v[j,active],v[max(0,j-1),active,1])]
            if not len(active):break
            paid+=15*len(active)
        field_cost+=w;track_cost+=paid
        assert not s.open and paid==stop[ix].sum()+15*lost[ix].sum()
        assert 61*(pos+1)-field_cost==15*s.bank[0]>=0
        assert 61*count-track_cost==15*s.bank[1]>=0
        logs.append((pos,video,n,w,paid,lost[ix].sum(),*s.bank))
    assert np.all(np.isin(stop,W)) and (stop<=sub.length.values).all()
    assert not lost[sub.main.values].any()
    return stop,lost,field_cost,track_cost,logs
def simulate(pack,labels,reps,tag,store=True,hook=None):
    r,z=pack[:2];start=perf_counter();data={};logs=[]
    shape=(len(reps),len(r))
    for k in labels:
        data[k]=dict(rep=np.asarray(reps),row=r.row.values,stop=np.empty(shape,np.int16),lost=np.empty(shape,bool),
            field=np.empty((len(reps),5),int),reserved=np.empty((len(reps),5),int),
            core=np.empty(shape),dual=np.empty(shape),final=np.empty(shape))
    for i,animal in enumerate(BOARS):
        ix=np.flatnonzero(r.ID1==animal)
        sub=r.iloc[ix].reset_index(drop=True)
        groups=list(sub.groupby('ID2',sort=False).indices.items())
        feature=z['feature'][:,ix]
        m=DelayedExtra(i);memo={}
        for label,d in data.items():
            for j,rep in enumerate(reps):
                st,ls,f,t,book=obtain(groups,sub,feature,label,i,rep)
                d['stop'][j,ix]=st;d['lost'][j,ix]=ls
                d['field'][j,i]=f;d['reserved'][j,i]=t
                logs.extend([(label,rep,animal,*a) for a in book])
            a,b,c=core_parts(r,z,i,ix,m,d['stop'][:,ix],d['lost'][:,ix],memo)
            for name,arr in zip(['final','core','dual'],[a,b,c]):d[name][:,ix]=arr
            if len(memo)>120000:memo.clear()
        print(tag,animal,round(perf_counter()-start,2),flush=True)
    book=pd.DataFrame(logs,columns=['policy','rep','boar','pos','video','n','field','reserved','lost','field_credit','track_credit'])
    assert len(book)==len(labels)*275*len(reps)
    assert (book.groupby(['rep','boar','pos']).video.nunique()==1).all()
    if store:
        put(book,tag+'_预算.csv.gz')
        for k,d in data.items():np.savez_compressed(C15/f'{tag}_{k}.npz',**d)
    if hook is not None:hook(data,book)
    return data
def saved(label,tag='dev'):
    with np.load(C15/f'{tag}_{label}.npz') as f:return dict(f)
def screening():
    pack,ids,sh,ev=load15();rows=[]
    for labels in [[MAIN,BASIC,'wide_both','season'],list(VAR)[:4],list(VAR)[4:]]:
        test=simulate(pack,labels,PILOT,'dev' if MAIN in labels else 'screen',store=(MAIN in labels))
        for key,d in test.items():
            for j,rep in enumerate(PILOT):
                obs,aux,p,raw=original14(pack,d,j,ids,sh)
                rows.append(stats_one(ev,obs['st'],p,dict(policy=key,rep=rep,**budget(d,j))))
        if MAIN in labels:
            old=v14_dev()
            for k in ['stop','lost','rep','row','field','reserved']:
                np.testing.assert_array_equal(test[MAIN][k],old[k])
            np.testing.assert_allclose(test[MAIN]['final'],old['final'],atol=1e-7,rtol=0)
        del test
    put(pd.DataFrame(rows),'续看筛查.csv')
if __name__=='__main__':screening()