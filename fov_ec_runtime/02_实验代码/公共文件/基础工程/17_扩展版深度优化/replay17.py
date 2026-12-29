"""Purchased observations in original and new paired orders. Earlier runs are read-only."""
from prep17 import *
from replay16 import arranged
from locked15 import DelayedExtra,core_parts
sys.path.insert(0,str(HERE17/'调度'))
from policy17 import choose17
RANDOM17=tuple(range(32000,32192))
BLOCKS17=tuple(range(33000,33064))
BATCHES17=[('random'+str(i),RANDOM17[i*48:(i+1)*48]) for i in range(4)]+[('blocks',BLOCKS17)]
def scope(rep):
    if rep in RANDOM17:return 'random192'
    if rep in BLOCKS17:return ('small_first','large_first','low_first','high_first')[(rep-33000)//16]
    return flag(rep)
def selector17(label,fold):
    if label==POLICY:return choose16(label,fold)
    return choose17(label,fold)
def scenario(groups,sub,rep):
    if rep<33000:return arranged(groups,sub,rep)
    kind=(rep-33000)//16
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
    s=selector17(name,fold)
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
            active=active[s.select(w,v[j,active,1])]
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
def simulate17(pack,labels,reps,tag,store=True,hook=None):
    r,z=pack[:2];start=perf_counter();data={};logs=[]
    shape=(len(reps),len(r))
    for k in labels:
        data[k]=dict(rep=np.asarray(reps),row=r.row.values,stop=np.empty(shape,np.int16),lost=np.empty(shape,bool),
            field=np.empty((len(reps),5),int),reserved=np.empty((len(reps),5),int),
            core=np.empty(shape))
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
            d['core'][:,ix]=b
            if len(memo)>120000:memo.clear()
        print(tag,animal,round(perf_counter()-start,2),flush=True)
    book=pd.DataFrame(logs,columns=['policy','rep','boar','pos','video','n','field','reserved','lost','field_credit','track_credit'])
    assert len(book)==len(labels)*275*len(reps)
    assert (book.groupby(['rep','boar','pos']).video.nunique()==1).all()
    if store:
        export17(book,tag+'_预算.csv.gz')
        for k,d in data.items():np.savez(CACHE17/f'{tag}_{k}.npz',**d)
    if hook is not None:hook(data,book)
    return data
def load17(label,tag='dev'):
    with np.load(CACHE17/f'{tag}_{label}.npz') as f:return dict(f)


def prepare(labels,batches):
    b=Bank17(False)
    for tag,reps in batches:
        d=simulate17(b.pack,list(dict.fromkeys(labels)),reps,tag)
        if tag=='dev':
            prev=dev16()
            for key,a in d[POLICY].items():np.testing.assert_allclose(a,prev[key],rtol=0,atol=1.e-10)
        del d
if __name__=='__main__':prepare([POLICY,*sys.argv[1:]],[('dev',PILOT)])
