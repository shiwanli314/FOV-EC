from dev18 import *
from gate18 import *
def end_method(prev,post,q,method):
    prior,uniform,own,full,motion,direct=post.T
    horizon,late,early,mid,time,_=q.T
    weighted=.75*prior+.25*uniform
    if method=='unchanged':return prev
    if method=='direct':return direct
    if method=='uniform':return uniform
    if method=='weighted':return weighted
    if method=='v17':return full
    if method=='horizon':return horizon
    if method=='late':return late
    if method=='avg':return .5*(horizon+weighted)
    if method=='triple':return (horizon+weighted+full)/3
    if method=='life':return (horizon+time*prior+(1.-time)*uniform)*.5
    if method=='late_pool':return .5*(horizon+full)
    if method=='prior_mix':return expit(.4*odds(horizon)+.4*odds(weighted)+.2*odds(prev))
    if method=='weighted_late':return .5*(late+weighted)
    if method=='early_mix':return .5*(uniform+own)
    if method=='prior_late':return expit(.35*odds(horizon)+.35*odds(full)+.3*odds(prev))
    raise ValueError(method)
class Study18(Bench):
    def __init__(self):
        super().__init__()
        self.six=self.fetch(CACHE18/'future18.npz')
        self.end18=self.fetch(HOME/'终点'/'scores_s.npz')
    def inputs(self,d,j):
        o=self.observe(d,j)
        o['neural']=self.six[np.searchsorted(W,o['st']),np.arange(len(self.r))].astype(float)
        return o
    def finish(self,o,standard,method):
        v=standard.copy()
        h=o['extend']&o['lost'];use=o['extend']&~h
        v[h]=self.later['exit'][h]
        v[use]=end_method(v[use],self.later['post'][use],self.six[5,use].astype(float),method)
        assert np.isfinite(v).all()
        return v
METHODS=['direct','uniform','weighted','v17','horizon','late','avg','triple','life','late_pool','prior_mix','weighted_late','early_mix','prior_late']
def develop():
    b=Study18();rows=[]
    for name in FINALISTS:
        d=load18(name)
        for j,rep in enumerate(PILOT):
            o=b.inputs(d,j)
            for method in (METHODS if name!='prior' else ['unchanged']):
                v=b.finish(o,o['v17'],method)
                rows.append(dict(name=name,rep=rep,method=method,field=d['field'][j].sum()/275,track=d['reserved'][j].sum()/len(b.r),
                    extend=o['extend'].sum(),received=o['seen'][b.r.valid].mean(),**metrics(b.ev,v,o)))
        print(name,flush=True)
    t=pd.DataFrame(rows);write18(t,'六窗候选比较.csv')
    g=t[t.rep>=0].groupby('method').mean(numeric_only=True)
    print(g[['main_AP','main_F1','main_FP','main_FN','valid_AP','valid_F1','valid_FP','valid_FN']].round(5).to_string())
if __name__=='__main__':develop()
