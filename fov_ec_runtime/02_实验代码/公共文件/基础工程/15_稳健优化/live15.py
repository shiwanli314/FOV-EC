"""Single-field callback implementation of the frozen study model, including earlier scores."""
from locked15 import *
from run import packet_source,reader
class System15(Candidate):
    def __init__(self,fold,policy=LIMIT):
        if policy not in (LIMIT,WIDE):raise ValueError('Unknown variant')
        self.policy=policy
        super().__init__(fold)
        self.extra15=Short15(fold)
    def reset(self):self.session=selector15(self.policy,self.fold)
    def acquire(self,read):
        first=read()
        if not first:raise ValueError('No registered trajectory')
        ids=list(first);packet=first
        n=len(ids);active=np.arange(n);used=31*n
        xy=np.full((n,W[-1],2),np.nan)
        stop=np.zeros(n,int);lost=np.zeros(n,bool)
        initial=np.empty(n);previous=np.empty(n);visible=np.empty((n,4))
        self.session.start(n);position=0
        for w in W:
            while position<w:
                if position:packet=read() or {}
                hit=np.array([ids[i] in packet for i in active],bool)
                lost[active[~hit]]=True
                active=active[hit]
                if not len(active):break
                xy[active,position]=np.array([packet[ids[i]] for i in active])
                position+=1
            if not len(active):
                self.session.finish();break
            stop[active]=w
            if w!=31:previous[active]=visible[active,1]
            visible[active]=self.base.prefix(xy[active,:w])
            if w==31:initial[active]=previous[active]=visible[active,1]
            active=active[self.session.select(w,visible[active,1])]
            if not len(active):break
            used+=15*len(active)
        assert not self.session.open and used==stop.sum()+15*lost.sum()
        if (stop<31).any():raise ValueError('All admissions require 31 positions')
        xy[np.arange(W[-1])[None,:]>=stop[:,None]]=np.nan
        return dict(ids=np.asarray(ids),stop=stop,lost=lost,field=w,reserved=used,frames=position,
                    xy=xy,visible=visible,initial=initial,previous=previous)
    def score(self,rec):
        xy,st,lost=rec['xy'],rec['stop'],rec['lost']
        assert np.isnan(xy[np.arange(W[-1])[None,:]>=st[:,None]]).all()
        n=len(st);groups=np.zeros(n,int)
        old=DelayedExtra.score(self,rec)
        aux,long=self.estimate(xy,st)
        e=np.zeros(n);short=np.zeros(n);extra=np.zeros((n,4))
        if lost.any():
            e[lost]=self.base.residual.expert_logits(xy,lost,st)
            short[lost]=self.short14.predict(xy[lost],st[lost])
            extra[lost]=self.extra15.predict(xy[lost],st[lost])
        obs=dict(p=old['scores'],dual=old['dualPrior'],e=e,st=st,lost=lost,cut=self.cut,
                  short=aux[:,0],long=long,mixture=aux[:,1])
        p13=terminal(obs,self.slope,aux)
        p14=changes(combine(p13,short,obs,self.slope),obs,aux,rec['visible'][:,1],groups)
        active=combine15(p14,obs,aux,self.slope,extra)
        sig=signals(obs,aux,rec['visible'][:,1],groups,rec['initial'],rec['previous'])
        y=revise(active,obs,sig,OPT)
        return dict(scores=y,classes=y>=self.cut,cut=self.cut)
def verify():
    verify_delayed_weights();xy,r=data(ROOT/'02_原始数据')
    pack,ids,sh,ev=load15();ref=pack[0];short=extra15(r)
    for key in r:np.testing.assert_array_equal(r[key],ref[key])
    logs=[];all_scores=ref[['row','ID1','ID2','ID3','valid','main','y','length','cut']].copy()
    all_scores['formal']=ref.lin_refit
    past=pd.read_csv(R14/'原序逐轨.csv.gz')
    np.testing.assert_array_equal(past.row,r.row)
    all_scores['v13']=past.v13
    labels={'v14':MAIN,'v15':LIMIT,'wide':WIDE}
    streams={k:np.empty(len(r)) for k in labels}
    for arm,label in labels.items():
        d=saved(label,'dev' if label==MAIN else 'finaldev')
        obs,aux,p14,sig=bank_signals(pack,d,0,ids,sh)
        v=p14 if arm=='v14' else revise(interrupt(obs,aux,p14,pack[2],short),obs,sig,OPT)
        if arm=='v14':np.testing.assert_allclose(v,past.v14,atol=1e-8,rtol=0)
        all_scores[arm]=v
        all_scores[arm+'_stop']=obs['st'];all_scores[arm+'_lost']=obs['lost']
    for i,animal in enumerate(BOARS):
        models={'v14':Candidate(i),'v15':System15(i),'wide':System15(i,WIDE)}
        videos=list(r[r.ID1==animal].groupby('ID2',sort=False))
        warm=packet_source(xy[max(videos,key=lambda q:len(q[1]))[1].index])
        for m in models.values():m.process(reader(warm));m.reset()
        bill={name:np.zeros(2,int) for name in labels};count=0
        for pos,(video,t) in enumerate(videos):
            ix=t.index.to_numpy();count+=len(ix);packets=packet_source(xy[ix])
            info=dict(boar=animal,video=video,n=len(t))
            for arm in np.roll(list(labels),pos%3):
                m=models[arm];src=reader(packets)
                start=perf_counter();rec=m.acquire(src);mid=perf_counter()
                s=m.score(rec);end=perf_counter()
                assert rec['frames']<=rec['field']
                np.testing.assert_array_equal(rec['ids'],np.arange(len(ix)))
                for col in ['stop','lost']:np.testing.assert_array_equal(rec[col],all_scores[arm+'_'+col].values[ix])
                np.testing.assert_allclose(s['scores'],all_scores[arm].values[ix],rtol=0,atol=1e-6)
                np.testing.assert_array_equal(s['classes'],all_scores[arm].values[ix]>=ref.cut.values[ix])
                streams[arm][ix]=s['scores']
                bill[arm]+=np.array([rec['field'],rec['reserved']])
                assert (m.session.bank>=0).all()
                np.testing.assert_array_equal(15*m.session.bank,61*np.array([pos+1,count])-bill[arm])
                info.update({arm+'_ms':1000*(end-start),arm+'_score_ms':1000*(end-mid),
                             arm+'_field':rec['field'],arm+'_reserved':rec['reserved'],arm+'_missed':rec['lost'].sum()})
            logs.append(info)
        print('live',animal,len(logs),flush=True)
    for name,v in streams.items():
        print(name,'max score difference',abs(v-all_scores[name]).max(),flush=True)
        all_scores[name+'_stream']=v
    put(all_scores,'原序逐轨.csv.gz')
    book=pd.DataFrame(logs);put(book,'逐视频回放.csv')
    print(book[['v14_ms','v15_ms','wide_ms']].quantile([.5,.95]))
if __name__=='__main__':verify()