"""Raw callback comparison of the previous and selected candidate, video by video."""
from chosen import *
from live import Refined
from run import packet_source,reader
class Candidate(Refined):
    def __init__(self,fold):
        super().__init__(fold)
        self.short14=Short14(fold)
    def reset(self):self.session=selector(MAIN,self.fold)
    def score(self,record):
        xy,stop,lost=record['xy'],record['stop'],record['lost']
        assert np.isnan(xy[np.arange(xy.shape[1])[None,:]>=stop[:,None]]).all()
        old=DelayedExtra.score(self,record)
        aux,long=self.estimate(xy,stop)
        e=np.zeros(len(stop));extra=e.copy()
        if np.any(lost):
            e[lost]=self.base.residual.expert_logits(xy,lost,stop)
            extra[lost]=self.short14.predict(xy[lost],stop[lost])
        obs=dict(p=old['scores'],e=e,dual=old['dualPrior'],cut=self.cut,st=stop,lost=lost,
                 short=aux[:,0],long=long,mixture=aux[:,1])
        s13=terminal(obs,self.slope,aux)
        fused=combine(s13,extra,obs,self.slope)
        final=changes(fused,obs,aux,record['visible'][:,1],np.zeros(len(stop),int))
        return dict(scores=final,cut=self.cut,classes=final>=self.cut,base=s13)
def verify():
    verify_delayed_weights();raw,r=data(ROOT/'02_原始数据')
    pack=data_pack();ref=pack[0];probs=short_bank(ref)
    for key in r:np.testing.assert_array_equal(r[key],ref[key])
    code={'v13':POLICY,'v14':MAIN};stages={};reference={}
    groups=pd.factorize(pd.MultiIndex.from_frame(ref[['ID1','ID2']]))[0]
    result=ref[['ID1','ID2','ID3','row','main','valid','length','y','cut']].copy()
    result['formal']=ref.lin_refit
    for name,label in code.items():
        d=get(label)
        obs,a,x,p,rawscore=inputs14(pack,label,d,0,probs)
        expected=x if name=='v13' else changes(p,obs,a,rawscore,groups)
        reference[name]=expected
        result[name+'_stop']=obs['st'];result[name+'_lost']=obs['lost']
        result[name]=expected
        stages[name]=np.zeros(len(r))
    logs=[]
    for i,animal in enumerate(BOARS):
        models=dict(v13=Refined(i),v14=Candidate(i))
        sub=r[r.ID1==animal];videos=list(sub.groupby('ID2',sort=False))
        warm=packet_source(raw[max(videos,key=lambda q:len(q[1]))[1].index])
        for model in models.values():model.process(reader(warm));model.reset()
        used={name:np.zeros(2,int) for name in models};count=0
        for pos,(video,sub) in enumerate(videos):
            ix=sub.index.to_numpy();packets=packet_source(raw[ix]);count+=len(ix)
            info=dict(boar=animal,video=video,n=len(ix))
            for name in (['v13','v14'] if pos%2 else ['v14','v13']):
                m=models[name];source=reader(packets)
                t=perf_counter();rec=m.acquire(source);mid=perf_counter()
                out=m.score(rec);end=perf_counter()
                np.testing.assert_array_equal(rec['ids'],np.arange(len(ix)))
                for k in ['stop','lost']:
                    np.testing.assert_array_equal(rec[k],result[name+'_'+k].values[ix])
                assert rec['frames']<=rec['field']
                stages[name][ix]=out['scores']
                np.testing.assert_allclose(out['scores'],reference[name][ix],atol=1.e-6,rtol=0)
                np.testing.assert_array_equal(out['classes'],reference[name][ix]>=ref.cut.values[ix])
                used[name]+=np.array([rec['field'],rec['reserved']])
                assert (m.session.bank>=0).all()
                np.testing.assert_array_equal(m.session.bank*15,61*np.array([pos+1,count])-used[name])
                info.update({name+'_ms':(end-t)*1e3,name+'_acquire':(mid-t)*1e3,
                      name+'_score':(end-mid)*1e3,name+'_field':rec['field'],name+'_paid':rec['reserved']})
            logs.append(info)
        print('live',animal,len(logs),flush=True)
    for name,values in stages.items():
        print(name,abs(values-reference[name]).max(),flush=True)
        result[name+'_stream']=values
    result['changed']=(result.v13>=result.cut)!=(result.v14>=result.cut)
    save(result,'原序逐轨.csv.gz');save(pd.DataFrame(logs),'逐段回放.csv')
    print(pd.DataFrame(logs)[['v13_ms','v14_ms']].quantile([.50,.95]))
if __name__=='__main__':verify()