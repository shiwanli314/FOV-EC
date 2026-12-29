"""End-to-end evaluation without access to the replay caches in the model."""
from duration import Duration,descriptors,vicinity,Expert,xyz
from selected import POLICY,terminal
from replay13 import *
from run import packet_source,reader

class Refined(DelayedExtra):
    def __init__(self,fold):
        self.fold=fold
        super().__init__(fold)
        self.endpoint=Expert(fold)
        self.duration=Duration(fold)
        self.slope=np.clip(odds(self.cut)/odds(self.base.residual.anchor),.3,1.25)
    def reset(self):
        self.session=choose(POLICY,self.fold)
    def estimate(self,xy,stop):
        # All enrolled trajectories have contributed 31 points. No cross-track data after 31.
        n=len(xy);idx=np.arange(n);context=vicinity(xy[:,:31])
        win=np.searchsorted(W,stop)
        xs=[];qs=[];ks=[];order=[]
        for w in W:
            ii=idx[stop==w]
            if not len(ii):continue
            obs=xy[ii,:w]
            q,k=xyz(obs)
            xs.append(descriptors(obs,context[ii]));qs.append(q);ks.append(k);order.extend(ii)
        rev=np.argsort(order)
        prob=self.duration.infer(np.vstack(xs)[rev],win)
        q=np.vstack(qs)[rev];k=np.vstack(ks)[rev]
        # Stack all hypothetical horizons for a single network call.
        ids,bins=np.where(win[:,None]<np.arange(7)[None,:])
        rows=np.r_[np.repeat(idx,5),ids]
        h=np.r_[np.repeat(stop,5)+np.tile([1,4,7,10,13],n),np.where(bins==6,119,38+15*bins)]
        val=self.endpoint.prob(q[rows],k[rows],stop[rows],h)
        a=val[:5*n].reshape(n,5).mean(1)
        by_slot=np.zeros((n,7),dtype='f');by_slot[ids,bins]=val[5*n:];by_slot[idx,win]=a
        return np.column_stack([a,(prob*by_slot).sum(1),prob[idx,win],prob[:,6]]),by_slot[:,6]
    def score(self,record):
        xy=record['xy'];stop=record['stop'];lost=record['lost']
        assert np.isnan(xy[np.arange(xy.shape[1])[None,:]>=stop[:,None]]).all()
        old=super().score(record)
        forecast,long=self.estimate(xy,stop)
        e=np.zeros(len(stop))
        e[lost]=self.base.residual.expert_logits(xy,lost,stop)
        obs=dict(p=old['scores'],e=e,dual=old['dualPrior'],cut=self.cut,st=stop,lost=lost,
                 short=forecast[:,0],long=long,mixture=forecast[:,1])
        p=terminal(obs,self.slope,forecast)
        return dict(scores=p,cut=self.cut,classes=p>=self.cut,base=old['scores'])
def verify():
    verify_delayed_weights()
    xy,r=data(ROOT/'02_原始数据')
    d=read(POLICY,'dev')
    ledger=pd.read_csv(OUT/'dev_预算账本.csv.gz')
    ledger=ledger[(ledger.policy==POLICY)&(ledger.rep==-1)]
    records=[]
    pr=np.zeros(len(r));ref=np.zeros(len(r))
    for i,animal in enumerate(BOARS):
        m=Refined(i);b=DelayedExtra(i)
        sub=r[r.ID1==animal]
        groups=list(sub.groupby('ID2',sort=False))
        warm=packet_source(xy[max(groups,key=lambda z:len(z[1]))[1].index])
        for model in [b,m]:
            model.process(reader(warm));model.reset()
        cap=charge=count=0
        for pos,(video,sub) in enumerate(groups):
            ix=sub.index.to_numpy();packets=packet_source(xy[ix])
            elapsed={}
            for arm in (['candidate','original'] if pos%2 else ['original','candidate']):
                model=m if arm=='candidate' else b
                callback=reader(packets)
                t=perf_counter();rec=model.acquire(callback);t1=perf_counter()
                result=model.score(rec);t2=perf_counter()
                elapsed[arm+'_ms']=(t2-t)*1000
                elapsed[arm+'_acq_ms']=(t1-t)*1000
                elapsed[arm+'_score_ms']=(t2-t1)*1000
                if arm=='original':
                    ref[ix]=result['scores']
                    continue
                for key in ['stop','lost']:np.testing.assert_array_equal(rec[key],d[key][0,ix])
                np.testing.assert_array_equal(rec['ids'],np.arange(len(ix)))
                np.testing.assert_allclose(result['base'],d['final'][0,ix],rtol=0,atol=1e-6)
                pr[ix]=result['scores']
                assert rec['frames']<=rec['field']
                cap+=rec['field'];charge+=rec['reserved'];count+=len(ix)
                row=ledger[(ledger.boar==animal)&(ledger.pos==pos)].iloc[0]
                assert row.video==video and row.field==rec['field'] and row.reserved==rec['reserved']
                np.testing.assert_array_equal(m.session.bank*15,[61*(pos+1)-cap,61*count-charge])
                assert (m.session.bank>=0).all()
            records.append(dict(boar=animal,video=video,n=len(ix),**elapsed))
        print('stream',animal,len(records),flush=True)
    check=pd.read_csv(OUT/'原序逐轨.csv.gz')
    np.testing.assert_array_equal(check.row,r.row)
    for key,v in [('candidate',pr),('original',ref)]:
        diff=np.abs(check[key].values-v)
        print(key,'max score difference',diff.max(),flush=True)
        assert diff.max()<1e-6
        np.testing.assert_array_equal(check[key]>=check.cut,v>=check.cut)
    stats=pd.DataFrame(records)
    write(stats,'逐视频实测.csv')
    write(pd.DataFrame(dict(row=r.row,raw_original=ref,raw_candidate=pr)),'原始坐标回放.csv.gz')
    print(stats[['original_ms','candidate_ms']].quantile([.5,.95]))
if __name__=='__main__':verify()