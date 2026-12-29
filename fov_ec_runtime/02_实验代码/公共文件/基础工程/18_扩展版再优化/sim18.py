"""Reserve at most one further 15-position block, only from earned credit at 91."""
from common18 import *
from locked17 import *
BASELINE='prior'
TRIALS18=tuple(range(42000,42192))
BLOCKS18=tuple(range(43000,43064))
BATCHES18=[('rnd'+str(i),TRIALS18[i*48:(i+1)*48]) for i in range(4)]+[('blocks',BLOCKS18)]
def scope18(rep):
    if rep in TRIALS18:return 'random192'
    if rep in BLOCKS18:return ('small_first','large_first','low_first','high_first')[(rep-43000)//16]
    return flag(rep)
OPTIONS={BASELINE:None}
for credit in [0,1,2,4,6,8]:
    OPTIONS['spare'+str(credit)]=dict(credit=credit)
for minval in [1,2,4,6,8]:
    OPTIONS['mass'+str(minval)]=dict(minval=minval)
def take_next(session,p,name):
    if name==BASELINE or not len(p) or min(session.bank)<=0:return np.array([],dtype=int)
    c=OPTIONS[name]
    credit,cap=map(int,session.bank)
    if credit<=c.get('credit',0):return np.array([],dtype=int)
    val=4*p*(1-p)
    score=val**1.5
    limit=c.get('limit',.02)
    rank=np.argsort(-score,kind='stable')[:cap]
    chosen=rank[score[rank]>=limit]
    needed=c.get('minval',0.)
    if score[chosen].sum()<needed:return np.array([],dtype=int)
    return chosen
def bill_extra(session,chosen):
    assert not session.open and len(chosen)>0 and session.bank[0]>0 and session.bank[1]>=len(chosen)
    session.bank-=np.array([1,len(chosen)])
def scenario(groups,sub,rep):
    if rep<43000:return arranged(groups,sub,rep)
    kind=(rep-43000)//16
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
    s=choose16(POLICY,fold)
    groups,code=scenario(groups,sub,rep)
    order=np.arange(len(groups))
    if code==-2:order=order[::-1]
    if code>=0:order=np.random.default_rng(4097+code).permutation(order)
    stop=np.zeros(len(sub),dtype=np.int16);lost=np.zeros(len(sub),bool)
    request=np.zeros(len(sub),bool)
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
            if w==91:at91=ix[stop[ix]==91]
            active=active[s.select(w,v[j,active,1])]
            if not len(active):break
            paid+=15*len(active)
        if w==91 and np.any(stop[ix]==91):
            chosen=take_next(s,v[-1,at91,1],name)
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
def simulate18(pack,labels,reps,tag,store=True,hook=None):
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
    assert (book.groupby(['rep','boar','pos']).video.nunique()==1).all()
    if store:
        write18(book,tag+'_预算.csv.gz')
        for k,d in data.items():np.savez(CACHE18/f'{tag}_{k}.npz',**d)
    if hook is not None:hook(data,book)
    return data
def load18(label,tag='dev'):
    with np.load(CACHE18/f'{tag}_{label}.npz') as f:return dict(f)



class Bench(Bank17):
    def __init__(self):
        super().__init__()
        self.previous_end=endpoints17(self)
        with np.load(CACHE18/'last.npz') as f:self.later=dict(f)
        np.testing.assert_array_equal(self.later['row'],self.r.row)
    def observe(self,d,j):
        o=self.infer(d,j);c=cues_locked(o)
        o['v17']=attach(classify(o,c),o,self.previous_end)
        o['wide']=attach(classify(o,c,wide=True),o,self.previous_end)
        e=o['extend']=d['extend'][j];o['before']=o['seen'].copy()
        assert (o['st'][e]==91).all() and not o['h'][e].any()
        o['seen'][e]=self.later['n'][e]
        o['lost']=o['h']|(e&(o['seen']<106))
        assert (o['seen']<=self.r.length.values).all()
        return o
def late_score(base,sel,post,mode):
    mix,natural,own,full,local,direct=post.T
    blend=(mix*.75+natural*.25)
    avg=.5*(full+mix)
    if mode=='base':return base
    if mode=='mix':return mix
    if mode=='natural':return natural
    if mode=='flast':return full
    if mode=='weighted':return blend
    if mode=='mean':return avg
    if mode=='pool':return .30*base+.7*blend
    if mode=='prior':return expit(.3*odds(base)+.7*odds(blend))
    if mode=='shrink':return expit(.20*odds(base)+.8*odds(avg))
    if mode=='arithmetic':return .3*base+.7*avg
    raise KeyError(mode)
def combine_post(o,later,mode='pool',base=None):
    p=o['v17'] if base is None else base
    s=p.copy();e=o['extend'];h=e&o['lost'];a=e&~o['lost']
    s[h]=later['exit'][h]
    s[a]=late_score(p[a],o['cut'][a],later['post'][a],mode)
    assert np.isfinite(s).all()
    return s
def compare_dev():
    b=Bench();reps=(-1,-2,0,1,2)
    rows=[]
    names=list(OPTIONS)
    for i in range(0,len(names),4):
        datasets=simulate18(b.pack,names[i:i+4],reps,'trial',store=False)
        for label,d in datasets.items():
            for j,rep in enumerate(reps):
                o=b.observe(d,j)
                for mode in (['base'] if label==BASELINE else ['base','mix','natural','flast','weighted','mean','pool','prior','shrink','arithmetic']):
                    v=combine_post(o,b.later,mode)
                    rows.append(dict(name=label,mode=mode,rep=rep,extended=o['extend'].sum(),exits=(o['extend']&o['lost']).sum(),
                      field=d['field'][j].sum()/275,track=d['reserved'][j].sum()/len(b.r),**metrics(b.ev,v,o)))
        del datasets
    table=pd.DataFrame(rows);write18(table,'106点开发比较.csv')
    print(table[table.rep==-1].sort_values('valid_AP',ascending=False)[['name','mode','field','track','extended','main_AP','valid_AP','valid_FP','valid_FN']].head().to_string(index=False))
if __name__=='__main__':compare_dev()
