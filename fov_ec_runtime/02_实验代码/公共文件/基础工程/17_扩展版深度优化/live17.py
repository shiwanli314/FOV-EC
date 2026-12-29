"""Raw callback implementation using the publication acquisition API, with no replay cache in prediction."""
from locked17 import *
from run import reader,packet_source
from locked15 import data,verify_delayed_weights
class Proposed17(Proposed):
    def __init__(self,fold,wide=False):
        super().__init__(fold)
        self.voluntary17=Future17(fold)
        self.end17=End17(fold)
        self.wide=wide
    def score(self,rec):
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
        chosen=alt if self.wide else main
        return dict(scores=chosen,classes=chosen>=self.cut,cut=self.cut,v16=scores,v17=main,wide=alt,
                    split=split)
def verify():
    verify_delayed_weights()
    xy,r=data(PROJECT/'02_原始数据')
    bank=Bank17();ends=endpoints17(bank);d=load17(POLICY);o=bank.infer(d,0)
    truth=compare_stages(o,ends)
    prior=pd.read_csv(PAPER17/'结果'/'逐轨判读.csv.gz')
    ref=prior[['row','ID1','ID2','ID3','main','valid','length','y','cut','stop','lost','seen']].copy()
    for col in ['row','ID1','ID2','ID3','valid','main','length','y']:
        np.testing.assert_array_equal(ref[col],r[col])
    for k,v in truth.items():ref[k]=v
    streams={k:np.zeros(len(r)) for k in ('v16','v17','wide')}
    logs=[]
    for fold,animal in enumerate(BOARS):
        m=Proposed17(fold)
        videos=list(r[r.ID1==animal].groupby('ID2',sort=False))
        warm=packet_source(xy[max(videos,key=lambda v:len(v[1]))[1].index])
        m.process(reader(warm));m.reset()
        bill=np.zeros(2,int);n=0
        for step,(video,t) in enumerate(videos):
            ix=t.index.to_numpy();n+=len(ix)
            src=reader(packet_source(xy[ix]));begin=perf_counter()
            rec=m.process(src)
            end=perf_counter()
            np.testing.assert_array_equal(rec['ids'],np.arange(len(ix)))
            for col in ['stop','seen','lost']:
                np.testing.assert_array_equal(rec[col],ref[col].values[ix])
            for k,s in streams.items():
                expected=ref[k].values[ix];s[ix]=rec[k]
                np.testing.assert_allclose(rec[k],expected,atol=2.e-6,rtol=0)
                np.testing.assert_array_equal(rec[k]>=m.cut,expected>=ref.cut.values[ix])
            np.testing.assert_array_equal(rec['classes'],rec['v17']>=m.cut)
            assert rec['field']>=rec['frames']
            bill+=np.array([rec['field'],rec['reserved']])
            np.testing.assert_array_equal(15*m.session.bank,61*np.array([step+1,n])-bill)
            assert (m.session.bank>=0).all()
            logs.append(dict(animal=animal,video=video,N=len(ix),field=rec['field'],reserved=rec['reserved'],
                             lost=rec['lost'].sum(),complete=rec['stop'].sum(),seen=rec['seen'].sum(),
                             base_ms=1000*(rec['split']-begin),extra_ms=1000*(end-rec['split']),full_ms=1000*(end-begin)))
        print(animal,len(logs),flush=True)
    for k,v in streams.items():
        print(k,'max diff',np.max(abs(ref[k]-v)),flush=True)
        ref[k+'_stream']=v
    np.testing.assert_allclose(ref.v16_stream,prior.scores,atol=1e-6,rtol=0)
    np.testing.assert_array_equal(ref.v16_stream>=ref.cut,prior.classes)
    assert 'strict16' not in sys.modules and 'donor16' not in sys.modules
    export17(ref,'原序逐轨.csv.gz');export17(pd.DataFrame(logs),'逐视频复算.csv')
if __name__=='__main__':verify()
