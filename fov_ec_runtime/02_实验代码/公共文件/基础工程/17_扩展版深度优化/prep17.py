"""Reusable row-aligned caches and an exact replay of the previous publication system."""
from common17 import *
from proposed import *
from locked15 import data_pack,Evaluation,joint_cache,grouped,PILOT,flag,compact
from replay16 import reread
from endpoint16 import receive,end_cache
from scipy.special import logit
class Bank17:
    def __init__(self,future=True):
        self.pack=data_pack()
        self.r,self.z,_,self.forecast,self.duration=self.pack
        self.ev=Evaluation(self.r);self.group=grouped(self.r);self.net=joint_cache(self.r)
        self.track=receive(self.r);self.end=end_cache(self.r)
        self.ending=.5*(self.track['b1']+self.end)
        if future:self.future=self.fetch(CACHE17/'future.npz')
    def fetch(self,filename):
        with np.load(filename) as f:
            np.testing.assert_array_equal(self.r.row,f['row'])
            return f['prob']
    def infer(self,ds,j):
        r=self.r;index=np.arange(len(r));st=ds['stop'][j];h=ds['lost'][j]
        ids=self.group;forecast=self.forecast;duration=self.duration;hist=self.z['feature'][:,:,1];net=self.net
        win=np.searchsorted(W,st);p=ds['core'][j]
        raw=hist[win,index];prior=hist[(win-1).clip(0),index]
        aux=duration[win,index];long=forecast[win,index,1];joint=net[win,index]
        a,b,_,t=aux.T;cut=odds(r.cut.values)
        mixed=t*long+(1-t)*b;v=odds(expit(odds(p)+.5*(mixed-p)))
        v=expit(v-(.75-.5*t)*(1-a)*np.tanh(abs(v-cut))*(st<91))
        obs=dict(p=p,st=st,cut=r.cut.values,lost=h)
        peer=changes(v,obs,aux,raw,ids)
        sig=signals(obs,aux,raw,ids,hist[0],prior)
        y=revise(peer,obs,sig,OPT)
        risk=1-np.sqrt(np.clip(joint[:,4]*t,0,1))
        gap=joint[:,0]-p;s=odds(y)
        m=s+.5*risk**2*gap/(1+(s-cut)**2)
        scores=expit(m+.75*np.tanh(abs(m-cut))*risk*gap)
        seen=np.where(h,self.track['n'],st)
        assert (st<=seen).all() and (seen<st+15).all()
        scores[h]=self.ending[h]
        assert np.isfinite(scores).all()
        old=dict(p=scores,st=st,h=h,seen=seen,cut=r.cut.values,base=p,joint=joint,aux=aux,long=long,raw=raw,prior=prior,
                 initial=hist[0],group=ids)
        if hasattr(self,'future'):old['extra']=self.future[win,index].astype(float)
        return old
def dev16():
    d=reread(POLICY,'locked')
    np.testing.assert_array_equal(d['rep'],PILOT)
    return d
def metrics(ev,s,out):
    result={}
    for key in ['main','valid','short']:
        m=ev.evaluate(s,out['seen'],key)
        for k in ['AP','F1','FP','FN','Brier','MAE']:
            result[key+'_'+k]=m[k]
    return result
def check17():
    d=dev16();model=Bank17(False)
    t=pd.read_csv(PAPER17/'结果'/'逐顺序结果.csv');records=[]
    for j,rep in enumerate(PILOT):
        v=model.infer(d,j)
        if not j:
            old=pd.read_csv(PAPER17/'结果'/'逐轨判读.csv.gz')
            np.testing.assert_array_equal(old.row,model.r.row)
            np.testing.assert_allclose(v['p'],old.scores,atol=1e-6,rtol=0)
            np.testing.assert_array_equal(v['p']>=old.cut.values,old.classes)
        for key in ('valid','main','short'):
            m=model.ev.evaluate(v['p'],v['seen'],key)
            ref=t[(t.rep==rep)&(t.cohort==key)].iloc[0]
            for k in ['AP','F1','FP','FN','Brier','MAE','Scored']:
                np.testing.assert_allclose(ref[k],m[k],atol=1e-10,rtol=0)
            records.append(dict(rep=rep,cohort=key,**m))
    export17(pd.DataFrame(records),'上一轮开发集复算.csv')
    print('verified',len(records))
if __name__=='__main__':check17()
