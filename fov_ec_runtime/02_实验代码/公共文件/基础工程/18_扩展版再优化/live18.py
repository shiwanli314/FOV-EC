"""Raw-coordinate replay, packet by packet. All eligibility decisions precede new observations."""
from locked18 import *
from acq18 import *
from later18 import Later,field31,coordinates
import acq18
acq18.coordinates=coordinates
sys.path.insert(0,str(HOME/'终点'))
from stable18 import End18
from locked15 import verify_delayed_weights

class Proposed18(Proposed17):
    def __init__(self,fold,policy=MAIN18):
        super().__init__(fold)
        self.policy18=policy
        self.net18=Forecaster(fold)
        self.conv=End18(fold)
        self.later18=Later(fold,self)
    def score(self,rec):
        raise RuntimeError('Use process(read) so any optional continuation is acquired and charged before scoring.')
    def initial_scores(self,rec):
        st=rec['stop'];h=rec['lost'];xy=rec['xy']
        raw=rec['visible'][:,1]
        groups=np.zeros(len(st),int)
        assert np.isnan(xy[np.arange(W[-1])[None,:]>=st[:,None]]).all()
        adjusted=field.terminal(raw,st,groups,self.base.time.ctx)
        p=self.extra.adjust(xy,st,adjusted)
        aux,long=self.estimate(xy,st)
        a,b,_,t=aux.T
        cut=odds(self.cut)
        # Corrections at the last purchased checkpoint for tracks released while still active.
        mixed=t*long+(1-t)*b
        z=odds(expit(odds(p)+.5*(mixed-p)))
        voluntary=expit(z-(.75-.5*t)*(1.-a)*np.tanh(abs(z-cut))*(st<91))
        obs=dict(p=p,st=st,lost=h,cut=self.cut)
        peer=changes(voluntary,obs,aux,raw,groups)
        sig=signals(obs,aux,raw,groups,rec['initial'],rec['previous'])
        y=revise(peer,obs,sig,OPT)
        joint=self.joint.predict(xy,st)
        gap=joint[:,0]-p
        risk=1.-np.sqrt(np.clip(joint[:,4]*t,0,1))
        s=odds(y)
        z=s+.5*risk**2*gap/(1.+(s-cut)**2)
        scores=expit(z+.75*np.tanh(abs(z-cut))*risk*gap)
        # Confirmed loss is the only route to a partially received last window.
        # This head replaces the voluntary estimate and does not consult any other exit rule.
        conditional=np.full(len(st),np.nan);endpoint=conditional.copy()
        if h.any():
            n=rec['seen'][h]
            f=feature_batch(rec['received'][h],n)
            conditional[h]=self.conditional.score(f,n,1)
            endpoint[h]=self.calibrator.infer(f,n)
            scores[h]=.5*(conditional[h]+endpoint[h])
        assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
        split=perf_counter()
        o=dict(p=scores,st=st,h=h,cut=np.full(len(h),self.cut),group=groups,
               raw=raw,initial=rec['initial'],prior=rec['previous'],aux=aux,joint=joint,
               extra=self.voluntary17.predict(xy,st))
        ends=np.full(len(st),np.nan)
        if h.any():
            ends[h]=self.end17.predict(rec['received'][h],rec['seen'][h],conditional[h],endpoint[h])
        cue=cues_locked(o)
        main=attach(classify(o,cue),o,ends)
        alt=attach(classify(o,cue,wide=True),o,ends)
        o.update(v17=main,wide=alt)
        return o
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
        ids=more['extra'];tail=more.pop('tail')
        hit=more['lost'][ids]
        if hit.any():s[ids[hit]]=self.later18.predict_lost(tail[hit],more['seen'][ids[hit]])
        if (~hit).any():
            idx=ids[~hit];xx=tail[~hit]
            post=self.later18.predict_later(xx,peer[idx])
            pred=self.net18.predict(xx,peer[idx],self.end17).astype(float)
            s[idx]=end_method(s[idx],post,pred,LATE18)
        assert np.isfinite(s).all() and np.all((s>=0)&(s<=1))
        return dict(**more,scores=s,classes=s>=self.cut,ids=rec['ids'],previous=o['v17'],cut=self.cut)

def verify(policy):
    freeze();verify_delayed_weights()
    arm='same91' if policy==COST18 else 'v18'
    xy,r=raw106()
    bank=Study18();d=load18(policy);assert d['rep'][0]==-1
    o=bank.inputs(d,0);expect=variants18(bank,o,policy)[arm]
    prior=pd.read_csv(P17/'结果'/'原序逐轨.csv.gz')
    ref=prior[['row','ID1','ID2','ID3','main','valid','length','y','cut','v17','wide']].copy()
    for col in ['row','ID1','ID2','ID3','valid','main','length','y']:
        np.testing.assert_array_equal(ref[col],r[col])
    ref['stop']=np.where(o['extend']&~o['lost'],106,o['st'])
    for col in ['seen','lost','extend']:ref[col]=o[col]
    ref[arm]=expect
    ref['previous_at_new_stops']=o['v17']
    if policy==COST18:
        np.testing.assert_allclose(o['v17'],ref.v17,atol=1.e-10,rtol=0)
        for col in ['stop','seen','lost']:np.testing.assert_array_equal(ref[col],prior[col])
    streams=np.zeros(len(r));logs=[]
    for i,animal in enumerate(BOARS):
        m=Proposed18(i,policy)
        videos=list(r[r.ID1==animal].groupby('ID2',sort=False))
        bill=np.zeros(2,int);n=0
        for step,(video,t) in enumerate(videos):
            ix=t.index.to_numpy();n+=len(ix)
            src=reader(packets(xy[ix]));calls=[0]
            def read():
                calls[0]+=1
                assert calls[0]<=106
                return src()
            start=perf_counter()
            rec=m.process(read)
            elapsed=1000*(perf_counter()-start)
            assert calls[0]<=rec['field']
            np.testing.assert_array_equal(rec['ids'],np.arange(len(ix)))
            for col in ['stop','seen','lost','extend']:
                np.testing.assert_array_equal(rec[col],ref[col].values[ix])
            np.testing.assert_allclose(rec['previous'],o['v17'][ix],atol=2.e-6,rtol=0)
            streams[ix]=rec['scores']
            np.testing.assert_allclose(streams[ix],expect[ix],atol=2.e-6,rtol=0)
            np.testing.assert_array_equal(rec['classes'],expect[ix]>=ref.cut.values[ix])
            bill+=np.array([rec['field'],rec['reserved']])
            np.testing.assert_array_equal(15*m.session.bank,61*np.array([step+1,n])-bill)
            assert (m.session.bank>=0).all()
            logs.append(dict(animal=animal,video=video,N=len(ix),field=rec['field'],calls=calls[0],reserved=rec['reserved'],
                             lost=rec['lost'].sum(),complete=rec['stop'].sum(),seen=rec['seen'].sum(),
                             extend=rec['extend'].sum(),full_ms=elapsed))
        np.testing.assert_array_equal(bill,[d['field'][0,i],d['reserved'][0,i]])
        print(policy,animal,len(logs),np.max(abs(streams[r.ID1==animal]-expect[r.ID1==animal])),flush=True)
    ref['stream']=streams
    write18(ref,arm+'_原序逐轨.csv.gz');write18(pd.DataFrame(logs),arm+'_逐视频复算.csv')
if __name__=='__main__':verify(sys.argv[1])
