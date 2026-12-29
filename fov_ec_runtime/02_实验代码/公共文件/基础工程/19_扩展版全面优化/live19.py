"""Verified purchase-callback entry points for online and separate offline inference."""
from locked19 import *
from live18 import Proposed18,raw106,reader,packets,additional,verify_delayed_weights,field31
from risk19 import Risk19
sys.path.insert(0,str(HERE19/'长窗'))
from alternate19b import Long19

class Proposed19(Proposed18):
    def __init__(self,fold,policy=ONLINE):
        self.policy19=policy
        super().__init__(fold,gate19(policy))
        self.reset()
        self.new=Risk19(fold);self.long=Long19(fold)
    def reset(self):
        self.session=session19(self.policy19,self.fold)
    def process(self,read):
        rec=self.acquire(read)
        more=additional(self.session,rec,read,self.policy18)
        o=self.initial_scores(rec)
        st=o['st'];h=o['h']
        xy=rec['xy'];peer=field31(xy[:,:31])
        x=np.zeros((len(st),6))
        for window in W:
            mask=st==window
            if mask.any():x[mask]=self.net18.predict(xy[mask,:window],peer[mask],self.end17)
        s=predicted18(o,x)
        if h.any():s[h]=self.conv.predict(rec['received'][h],rec['seen'][h],o['v17'][h])
        o['extend']=more['extend'];o['neural']=x
        q=np.zeros((len(st),15))
        for window in W:
            mask=(st==window)&~h&~more['extend']
            if mask.any():q[mask]=self.new.predict(xy[mask,:window],peer[mask],self.end17)
        ids=more['extra'];tail=more.pop('tail')
        hit=more['lost'][ids]
        if hit.any():s[ids[hit]]=self.later18.predict_lost(tail[hit],more['seen'][ids[hit]])
        if (~hit).any():
            idx=ids[~hit];xx=tail[~hit]
            post=self.later18.predict_later(xx,peer[idx])
            pred=self.net18.predict(xx,peer[idx],self.end17).astype(float)
            s[idx]=end_method(s[idx],post,pred,LATE18)
        assert np.isfinite(s).all() and np.all((s>=0)&(s<=1))
        new=updated(o,s,q,LIMIT19,.25)
        if (~hit).any():new[idx]=self.long.predict(xx,peer[idx])
        chosen=s if self.policy19==BATCH else new
        return dict(**more,scores=chosen,classes=chosen>=self.cut,ids=rec['ids'],upgraded=new,previous=s,cut=self.cut)


def batch_prepare(model,blocks):
    """Consume the first 31 packets once per field. Only continuation packets are requested later."""
    store=[];measure=[];sizes=[]
    for read in blocks:
        paid=[read() for _ in range(31)]
        ids=list(paid[0])
        first=np.array([[frame[idx] for frame in paid] for idx in ids],dtype=float)
        measure.append(load_cost(model.base.prefix(first)[:,1],'light'))
        sizes.append(len(ids))
        def buffered(read=read,cache=iter(paid)):
            try:return next(cache)
            except StopIteration:return read()
        store.append(buffered)
    return store,measure,sizes
def batch_process(model,blocks):
    assert model.policy19==BATCH and 1<=len(blocks)<=64
    model.reset()
    store,measure,sizes=batch_prepare(model,blocks)
    order=sorted(range(len(measure)),key=lambda i:measure[i])
    cost=np.array([len(blocks)*31,31*sum(sizes)],int);ceiling=np.array([len(blocks),sum(sizes)])*61
    while order:
        idx=order.pop(-1 if model.session.bank[0]>=5 else 0)
        v=model.process(store[idx])
        cost+=np.array([v['field']-31,v['reserved']-31*sizes[idx]])
        assert np.all(cost<=ceiling)
        yield idx,v,measure[idx],cost.copy()

def verify(policy):
    fingerprint();verify_delayed_weights()
    assert policy in (BATCH,ONLINE)
    arm,tag=('batch19','offline') if policy==BATCH else ('v19','dev')
    xy,r=raw106()
    b=Project19();d=load19(policy,tag);assert d['rep'][0]==-1
    o=b.features(d,0);expected=arms(b,o,policy)
    prior=pd.read_csv(P18/'结果'/'v18_原序逐轨.csv.gz')
    ref=prior[['row','ID1','ID2','ID3','main','valid','length','y','cut','v18']].copy()
    for col in ['row','ID1','ID2','ID3','valid','main','length','y']:
        np.testing.assert_array_equal(ref[col],r[col])
    ref['stop']=np.where(o['extend']&~o['lost'],106,o['st'])
    for col in ['seen','lost','extend']:ref[col]=o[col]
    for k,v in expected.items():ref[k]=v
    streams=np.zeros(len(r));logs=[]
    for i,animal in enumerate(BOARS):
        m=Proposed19(i,policy)
        videos=list(r[r.ID1==animal].groupby('ID2',sort=False))
        bill=np.zeros(2,int);n=0
        calls=np.zeros(len(videos),int)
        def source(t,j):
            src=reader(packets(xy[t.index.to_numpy()]))
            def read():
                calls[j]+=1
                assert calls[j]<=106
                return src()
            return read
        if policy==BATCH:
            gen=batch_process(m,[source(t,j) for j,(_,t) in enumerate(videos)])
        else:
            gen=((j,m.process(source(t,j)),np.nan,None) for j,(_,t) in enumerate(videos))
        for step,(j,rec,priority,total) in enumerate(gen):
            video,t=videos[j];ix=t.index.to_numpy();n+=len(ix)
            assert calls[j]<=rec['field']
            np.testing.assert_array_equal(rec['ids'],np.arange(len(ix)))
            for col in ['stop','seen','lost','extend']:
                np.testing.assert_array_equal(rec[col],ref[col].values[ix])
            np.testing.assert_allclose(rec['previous'],o['v18'][ix],atol=2.e-6,rtol=0)
            np.testing.assert_allclose(rec['upgraded'],expected['v19' if policy==ONLINE else 'batch_joint'][ix],atol=2.e-6,rtol=0)
            streams[ix]=rec['scores']
            np.testing.assert_allclose(streams[ix],expected[arm][ix],atol=2.e-6,rtol=0)
            np.testing.assert_array_equal(rec['classes'],expected[arm][ix]>=ref.cut.values[ix])
            bill+=np.array([rec['field'],rec['reserved']])
            np.testing.assert_array_equal(15*m.session.bank,61*np.array([step+1,n])-bill)
            assert (m.session.bank>=0).all()
            if total is None:total=bill
            logs.append(dict(animal=animal,video=video,step=step,original=j,N=len(ix),field=rec['field'],calls=calls[j],reserved=rec['reserved'],
                             lost=rec['lost'].sum(),complete=rec['stop'].sum(),seen=rec['seen'].sum(),
                             extend=rec['extend'].sum(),priority=priority,paid_field=total[0],paid_track=total[1]))
        np.testing.assert_array_equal(bill,[d['field'][0,i],d['reserved'][0,i]])
        np.testing.assert_array_equal(total,bill)
        print(policy,animal,len(logs),np.max(abs(streams[r.ID1==animal]-expected[arm][r.ID1==animal])),flush=True)
    ref['stream']=streams
    write19(ref,arm+'_原序逐轨.csv.gz');write19(pd.DataFrame(logs),arm+'_逐视频复算.csv')
if __name__=='__main__':verify(sys.argv[1])
