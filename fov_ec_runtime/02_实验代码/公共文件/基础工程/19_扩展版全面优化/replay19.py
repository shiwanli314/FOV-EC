"""Prospective sequence is never reordered in online arms. Offline arms pay 31 for each video in a block."""
from pilot19 import *
import sim18
from policy16 import Schedule16
TRIALS19=tuple(range(52000,52192))
BLOCKS19=tuple(range(53000,53064))
BATCHES19=[('rand'+str(i),TRIALS19[i*48:(i+1)*48]) for i in range(4)]+[('blocks',BLOCKS19)]
def scope19(rep):
    if rep in TRIALS19:return 'random192'
    if rep in BLOCKS19:return ('small_first','large_first','low_first','high_first')[(rep-53000)//16]
    return flag(rep)
MEASURE={}
for k in (4,8,16,64):
    for criterion in ('mass','breadth','size','ratio'):
        MEASURE[f'batch{k}_{criterion}']=(k,criterion)
QUEUE={}
for k in [8,16,32,64]:
    for c in [2,3,5,7]:
        for typ in ('mass','breadth','size'):
            QUEUE[f'queue{k}_{c}_{typ}']=(k,c,typ)
for k in [16,32,64]:
    for c in [3,4,5,6,7,8,9]:
        for method in ['mass','breadth','size','capped','linear','asymmetric','high','light','count']:
            QUEUE[f'queue{k}_{c}_{method}']=(k,c,method)
def load_cost(p,criterion):
    w=4*p*(1.-p)
    if criterion=='mass':return (w**1.5).sum()
    if criterion=='breadth':return (w**.7).sum()
    if criterion=='size':return len(p)
    if criterion=='ratio':return w.sum()/np.sqrt(len(p))
    if criterion=='capped':return np.minimum(p,1-p).sum()
    if criterion=='linear':return w.sum()
    if criterion=='asymmetric':return np.minimum(2*p,1-p).sum()
    if criterion=='high':return np.sum(p*(1.+w))
    if criterion=='light':return np.sum(w**.35)
    if criterion=='count':return np.sum((p>.05)&(p<.95))
    raise ValueError(criterion)
def scheduled(order,groups,v,name):
    if name not in MEASURE:return order
    k,criterion=MEASURE[name]
    def rank(j):return load_cost(v[0,groups[j][1],1],criterion)
    return np.array([j for pos in range(0,len(order),k) for j in sorted(order[pos:pos+k],key=rank)])
def session19(label,i):
    if label not in MEASURE and label not in QUEUE and label not in [MAIN18,'m2r1','spare0',COST18]:
        sys.path.insert(0,str(HERE19/'调度'))
        from policy19 import choose19,extra19
        OPTIONS[label]=extra19(label)
        return choose19(label,i)
    return choose16(POLICY,i)
def gate19(label):
    if label in QUEUE:return 'spare0'
    if label in MEASURE:return 'spare0'
    return label
def scenario(groups,sub,rep):
    if rep<53000:return arranged(groups,sub,rep)
    kind=(rep-53000)//16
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
    s=session19(name,fold)
    groups,code=scenario(groups,sub,rep)
    order=np.arange(len(groups))
    if code==-2:order=order[::-1]
    if code>=0:order=np.random.default_rng(4097+code).permutation(order)
    order=scheduled(order,groups,v,name)
    stop=np.zeros(len(sub),dtype=np.int16);lost=np.zeros(len(sub),bool)
    request=np.zeros(len(sub),bool)
    logs=[];field_cost=track_cost=count=0
    for pos,id0 in enumerate(order):
        if name in QUEUE:
            k,credit,typ=QUEUE[name]
            if not pos%k:
                pool=sorted(order[pos:pos+k],key=lambda i:load_cost(v[0,groups[i][1],1],typ))
            id0=pool.pop(-1 if s.bank[0]>=credit else 0)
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
            if w==91:at91=ix[stop[ix]==91]
            active=active[s.select(w,v[j,active,1])]
            if not len(active):break
            paid+=15*len(active)
        if w==91 and np.any(stop[ix]==91):
            chosen=take_next(s,v[-1,at91,1],gate19(name))
            if len(chosen):
                request[at91[chosen]]=True
                bill_extra(s,chosen)
                w+=15;paid+=15*len(chosen)
        field_cost+=w;track_cost+=paid
        assert not s.open and paid==stop[ix].sum()+15*(lost[ix].sum()+request[ix].sum())
        assert 61*(pos+1)-field_cost==15*s.bank[0]>=0
        assert 61*count-track_cost==15*s.bank[1]>=0
        logs.append((pos,video,n,w,paid,lost[ix].sum(),request[ix].sum(),*s.bank))
    assert np.all(np.isin(stop,W)) and (stop<=sub.length.values).all()
    assert not lost[sub.main.values].any()
    return stop,lost,field_cost,track_cost,logs,request
def simulate19(pack,labels,reps,tag,store=True,hook=None):
    r,z=pack[:2];start=perf_counter();data={};logs=[]
    shape=(len(reps),len(r))
    for k in labels:
        data[k]=dict(rep=np.asarray(reps),row=r.row.values,stop=np.empty(shape,np.int16),lost=np.empty(shape,bool),
            field=np.empty((len(reps),5),int),reserved=np.empty((len(reps),5),int),
            core=np.empty(shape),extend=np.empty(shape,bool))
    for i,animal in enumerate(BOARS):
        ix=np.flatnonzero(r.ID1==animal)
        sub=r.iloc[ix].reset_index(drop=True)
        groups=list(sub.groupby('ID2',sort=False).indices.items())
        feature=z['feature'][:,ix]
        m=DelayedExtra(i);memo={}
        for label,d in data.items():
            for j,rep in enumerate(reps):
                st,ls,f,t,book,ext=obtain(groups,sub,feature,label,i,rep)
                d['extend'][j,ix]=ext;d['stop'][j,ix]=st;d['lost'][j,ix]=ls
                d['field'][j,i]=f;d['reserved'][j,i]=t
                logs.extend([(label,rep,animal,*a) for a in book])
            a,b,c=core_parts(r,z,i,ix,m,d['stop'][:,ix],d['lost'][:,ix],memo)
            d['core'][:,ix]=b
            if len(memo)>120000:memo.clear()
        print(tag,animal,round(perf_counter()-start,2),flush=True)
    book=pd.DataFrame(logs,columns=['policy','rep','boar','pos','video','n','field','reserved','lost','extend','field_credit','track_credit'])
    assert len(book)==len(labels)*275*len(reps)
    assert (book.groupby(['rep','boar','video']).pos.size()==len(labels)).all()
    if store:
        write19(book,tag+'_预算.csv.gz')
        for k,d in data.items():np.savez(CACHE19/f'{tag}_{k}.npz',**d)
    if hook is not None:hook(data,book)
    return data
def load19(label,tag='dev'):
    with np.load(CACHE19/f'{tag}_{label}.npz') as f:return dict(f)



