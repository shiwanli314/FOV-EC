"""Score-only candidates. Exact R17 acquisition for every track in this comparison."""
from sim18 import *
def prepare_gate(o,x):
    p=o['v17'];cut=o['cut'];z=odds(p);c=odds(cut)
    avg,long,soon,mid,survive,drop=x.T
    prev,full,early,_,life=o['joint'].T
    mixed,_,initial,_,lasting,p0,_,p2,lin,vcl,alh=o['extra'].T
    a,b,h,t=o['aux'].T
    r=1.-np.sqrt((life*t).clip(0,1))
    risk=1.-(life*t*survive*p2).clip(0,1)**.25
    def move(q):return (odds(q)-z).clip(-1.5,1.5)
    def down(q):return move(q).clip(-1,0)
    def up(q):return move(q).clip(0,1.)
    strength=(o['st']>31)*(o['raw']>=o['prior'])
    q=np.sqrt(full*lasting)
    time=(o['st']-31)/60
    return dict(s=z,c=c,r=risk,taper=1/(1+(z-c)**2),
        forecast=move(avg),last=move(long),early=move(soon),middle=move(mid),
        support=up(np.minimum(long,avg)),tilt=up(np.minimum(q,long)),correction=down(np.maximum(long,avg)),
        first=down(np.maximum(initial,soon)),late=down(np.maximum(avg,mixed))*time,
        safe=down(np.maximum(avg,prev)),stable=down(np.maximum(q,long)),joint=down(np.maximum(early,soon)),
        imminent=down(np.maximum(early,soon))*risk,
        blend=down(np.sqrt(prev*avg))*risk,expiry=move(avg)*risk,
        persistent=up(np.minimum(full,long))*(1-risk),growth=up(np.minimum(avg,long))*strength,
        caution=down(np.maximum(avg,prev))*risk**2,slow=down(np.maximum(avg,long))*risk**2,
        boost=up(np.minimum(long,lasting)),growing=up(long)*strength,
        at_risk=down(np.maximum.reduce([avg,prev,mixed]))*(r>.55),
        end_now=down(np.maximum(early,soon))*(r>.65),flow=move(long)*survive,
        near=down(np.maximum(early,soon))*drop,avg=avg-p,refine=(long-p)*(1-risk),
        limit=down(np.maximum(long,lasting))*(r<.5),also=down(np.maximum(avg,long))*(r>.5),
        alt=move(avg)*(o['st']>=76),archive=(o['wide']-p))
def apply_gate(o,feat,mod,guard=None):
    if not mod and not guard:return o['v17']
    c=feat['c']
    s=feat['s']+feat['taper']*sum(feat[k]*v for k,v in mod.items())
    if guard:
        d=np.clip(sum(feat[k]*v for k,v in guard.items()),-.9,.9)
        z=s+np.tanh(abs(s-c))*d
        np.testing.assert_array_equal(z>=c,s>=c)
        s=z
    return np.where(o['h'],o['v17'],expit(s))
def source17():
    t=load17(POLICY)
    t['extend']=np.zeros_like(t['lost'])
    return t
def pilot():
    b=Bench();d=source17();net=b.fetch(CACHE18/'future18.npz')
    rows=[]
    for j in range(8):
        o=b.observe(d,j)
        f=prepare_gate(o,net[np.searchsorted(W,o['st']),np.arange(len(b.r))].astype(float))
        def put(name,s):rows.append(dict(name=name,rep=d['rep'][j],**metrics(b.ev,s,o)))
        put('v17',o['v17'])
        for k in f:
            if k in ['s','c','r','taper','archive']:continue
            put('move_'+k,apply_gate(o,f,{k:.3}))
            put('rank_'+k,apply_gate(o,f,{},{k:.35}))
    t=pd.DataFrame(rows);write18(t,'原停点未中断筛查.csv')
    g=t[t.rep>=0].groupby('name').mean();g=g-g.loc['v17']
    cols=['main_AP','main_F1','main_FP','main_FN','valid_AP','valid_F1','valid_FP','valid_FN']
    print(g.sort_values('valid_AP',ascending=False).head(6)[cols].round(5).to_string())
    print(g[g.valid_FN<=1].sort_values('valid_F1',ascending=False).head(6)[cols].round(5).to_string())
if __name__=='__main__':pilot()
