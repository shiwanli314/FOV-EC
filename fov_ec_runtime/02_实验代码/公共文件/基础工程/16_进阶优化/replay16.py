"""Compare the selected policy with the previous primary. Simulate only paid windows."""
from origin16 import *
sys.path.insert(0,str(BASE/'调度'))
from policy16 import choose16
DEV_POL16='flat_late'
RANDOM16=tuple(range(22000,22192))
BLOCK16=tuple(range(26064,26128))
TRIALS=[('rnd'+str(i),RANDOM16[i*48:(i+1)*48]) for i in range(4)]+[('blocks',BLOCK16)]
def part(rep):
    if rep in RANDOM16:return 'random192'
    if rep in BLOCK16:return ('small_first','large_first','low_first','high_first')[(rep-26064)//16]
    return flag(rep)
def scenario(groups,sub,rep):
    if rep<26064:return arranged(groups,sub,rep)
    kind=(rep-26064)//16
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
    s=selector15(name,fold) if name==LIMIT else choose16(name,fold)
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
def simulate16(pack,labels,reps,tag,store=True,hook=None):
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
        export(book,tag+'_预算.csv.gz')
        for k,d in data.items():np.savez_compressed(C16/f'{tag}_{k}.npz',**d)
    if hook is not None:hook(data,book)
    return data
def reread(label,tag='dev'):
    with np.load(C16/f'{tag}_{label}.npz') as f:return dict(f)

def pilot_schedule():
    data=simulate16(data_pack(),[LIMIT,DEV_POL16],PILOT,'dev')
    for k,b in v15data().items():np.testing.assert_allclose(b,data[LIMIT][k],atol=1.e-8,rtol=0)
if __name__=='__main__':pilot_schedule()
