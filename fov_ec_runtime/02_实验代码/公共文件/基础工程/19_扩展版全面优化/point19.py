"""Two independently toggled prediction changes. All thresholds and releases stay fixed."""
from replay19 import *
from combo19 import candidate
ONLINE='fresh_next'
BATCH='queue64_5_light'
def updated(o,p,q,rate=.30,lift=.25):
    # Each field is scored together once its acquisitions are finished.
    s=odds(p);d=s-odds(o['cut'])
    shift=np.tanh(odds(o['raw'])-odds(o['prior']))
    field_drift=context(o['group'],shift,np.ones(len(s)))
    support=np.clip(odds(np.minimum(q[:,0],o['neural'][:,0]))-s,0,1.)
    out=expit(s+(rate*field_drift+lift*support)/(1.+d*d))
    return np.where(~(o['h']|o['extend']),out,p)
class Project19(Research):
    def __init__(self):
        super().__init__()
        self.long=self.fetch(HERE19/'长窗'/'long19b.npz')
        assert self.risk is not None
    def predict(self,o,rate=.30,lift=.25,late=True):
        p=updated(o,o['v18'],o['risk19'],rate,lift)
        if late:
            m=o['extend']&~o['lost']
            p[m]=self.long[m]
        assert np.isfinite(p).all()
        return p
def test19():
    b=Project19();rows=[]
    for name in [MAIN18,ONLINE,'wealth_low','safe_quiet',BATCH]:
        if name==BATCH:
            with np.load(CACHE19/'batch_original.npz') as f:d=dict(f)
        else:d=candidate(name)
        for j,rep in enumerate(d['rep']):
            o=b.features(d,j)
            for k,(r,l,m) in dict(old=(0,0,False),long=(0,0,True),all=(.3,.25,True),
                light=(.2,.25,True),mod=(.3,.25,False),hold=(0,.25,True)).items():
                p=b.predict(o,r,l,m) if k!='old' else o['v18']
                rows.append(dict(name=name,rep=rep,rule=k,**check(b,o,p)))
    t=pd.DataFrame(rows);write19(t,'四项模块开发比较.csv')
    for z in [t[t.rep==-1],t[t.rep>=0]]:
        g=z.groupby(['name','rule']).mean()
        print(g.loc[g.index.get_level_values(0).isin([ONLINE,BATCH]),['main_AP','main_F1','main_FP','main_FN','valid_AP','valid_F1','valid_FP','valid_FN','short_FP','short_FN']].round(6).to_string())
if __name__=='__main__':test19()