"""Frozen R17. All modifications are score-only, with R16 field and track costs unchanged."""
from replay17 import *
from locked15 import context
sys.path.insert(0,str(HERE17/'终点'))
from end17c import End17
from forecast17 import Future17
SELECTED='steep_trend_supported'
SECONDARY='continuous_trend_supported'
def cues_locked(o):
    y=o['p'];q=odds(y);c=odds(o['cut'])
    f,l,_,_,survive=o['joint'].T
    _,b,_,t=o['aux'].T
    own,_,_,_,lasting=o['extra'][:,:5].T
    risk=1.-np.sqrt(np.clip(t*survive,0,1))
    down=np.clip(odds(np.sqrt(f*b))-q,-1.,0.)
    support=np.clip(odds(np.minimum(own,lasting))-q,0.,1.)
    up=support*(o['raw']>=o['prior'])
    def average(v):return context(o['group'],v,np.ones(len(y)))
    change=odds(average(o['raw']))-odds(average(o['initial']))
    ranking=.3*np.clip(odds(f)-q,-1.5,1.5)*risk+.1*change+.35*np.clip(odds(np.minimum(l,lasting))-q,0.,1.)
    return dict(q=q,c=c,down=down,up=up,risk=risk,ranking=ranking)
def classify(o,d,wide=False,rank=True,positive=True,negative=True):
    # The two options differ only in the continuity interval for the downward correction.
    v=np.clip((d['risk']-(.55 if wide else .65))/(.4 if wide else .25),0.,1.)
    c=d['c'];q=d['q']
    z=q+(.5*v*d['down']*negative+.15*d['up']*positive)/(1+(q-c)**2)
    if rank:
        v=z+np.tanh(abs(z-c))*np.clip(d['ranking'],-.9,.9)
        np.testing.assert_array_equal(v>=c,z>=c)
        z=v
    return np.where(o['h'],o['p'],expit(z))
def attach(early,o,ends):
    x=early.copy();x[o['h']]=ends[o['h']]
    assert np.isfinite(x).all()
    return x
def compare_stages(o,ends):
    d=cues_locked(o);s=classify(o,d)
    mix=lambda x:attach(x,o,ends)
    no_rank=mix(classify(o,d,rank=False));candidate=mix(s)
    np.testing.assert_array_equal(no_rank>=o['cut'],candidate>=o['cut'])
    return dict(v16=o['p'],early_only=s,exit_only=mix(o['p']),no_rank=no_rank,
        no_recovery=mix(classify(o,d,positive=False)),no_suppression=mix(classify(o,d,negative=False)),
        v17=candidate,wide=mix(classify(o,d,wide=True)))
def endpoints17(bank):return bank.fetch(HERE17/'终点'/'scores_c.npz')
def before():
    bank=Bank17();ev=bank.ev;ends=endpoints17(bank);ds=load17(POLICY);rows=[]
    for j,rep in enumerate(PILOT):
        o=bank.infer(ds,j)
        for label,v in compare_stages(o,ends).items():
            rows.append(dict(rep=rep,model=label,**metrics(ev,v,o)))
    t=pd.DataFrame(rows)
    previous=pd.read_csv(RES/'候选联合筛选.csv')
    for k,v in [('v17',SELECTED),('wide',SECONDARY)]:
        x=t[t.model==k].set_index('rep')
        y=previous[(previous.schedule==POLICY)&(previous.name==v)].set_index('rep')
        for m in ['main_AP','main_F1','main_FP','main_FN','valid_FP','valid_FN','valid_F1','short_FP','short_FN']:
            np.testing.assert_allclose(x[m],y[m],atol=1e-9,rtol=0)
    export17(t,'固定组合开发结果.csv')
    print(t[(t.rep==-1)&t.model.isin(['v16','v17','wide'])].round(6).to_string(index=False))
if __name__=='__main__':before()
