"""Develop score adjustments on the original five-animal data, at fixed original threshold."""
from common19 import *
from locked18 import *
from scipy.special import expit
def parent(b,o):
    return b.finish(o,attach(predicted18(o,o['neural']),o,b.end18),LATE18)
class Research(Study18):
    def __init__(self):
        super().__init__()
        self.risk=self.fetch(CACHE19/'risk.npz') if (CACHE19/'risk.npz').exists() else None
    def features(self,d,j):
        o=self.inputs(d,j)
        o['v18']=parent(self,o)
        if self.risk is not None:
            o['risk19']=self.risk[np.searchsorted(W,o['st']),np.arange(len(self.r))].astype(float)
        return o
def signals19(o):
    # No actual lengths, no labels, no dose and no identifiers.
    z=o['risk19']
    pred,near,later,complete,haz,bridge,lasting,free,own,whole,short,v,a,b,u=z.T
    joint,full,early,_,life=o['joint'].T
    f17,_,soon,_,far,g0,_,g2,lin,vcl,alh=o['extra'].T
    f18,long,immediate,mid,final,h0=o['neural'].T
    score=o['v18'];c=o['cut'];t=o['st'];start=o['initial'];p=o['raw']
    prior=o['prior'];s=odds(score);dist=s-odds(c)
    duration=(final*life*g2*lasting).clip(0,1)**.25
    risk=1-duration
    margin=np.minimum.reduce([v,a,b,u])
    q=np.maximum.reduce([near,later,complete]);separate=np.minimum.reduce([near,later,complete])
    def d(v):return np.clip(odds(v)-s,-1.6,1.6)
    def lo(v):return d(v).clip(-1,0)
    def hi(v):return d(v).clip(0,1.)
    change=np.tanh(odds(p)-odds(prior))
    trend=np.tanh((odds(p)-odds(start))*.5)
    stable=(t>31)&(change>=0)
    up=hi(complete);down=lo(np.maximum(pred,complete))
    agree=np.minimum(complete,long)
    pop=lambda x:context(o['group'],x,np.ones(len(s)))
    gain=np.tanh(odds(pop(p))-odds(pop(start)))
    mean=pop(score);growth=pop(change)
    # Criteria in log-odds space. Rank-only and decision corrections are tested separately.
    return dict(pred=d(pred),long=d(complete),short=d(near),unconstrained=d(free),direct=d(own),
          down=down,shortfall=lo(q),protect=hi(separate),support=up,supporting=hi(np.minimum(pred,complete)),
          healthy=up*duration,edge=lo(np.maximum(pred,joint))*risk,weak=down*risk,thin=down*(risk>.5),
          appears=up*stable,partial=hi(np.minimum(joint,complete)),final=hi(agree),passing=hi(agree)*stable,
          high_risk=lo(np.maximum(near,soon))*haz,uncertain=lo(np.maximum(complete,long))*(risk>.5),
          failing=lo(margin),linear=lo(u),alh=lo(a),vcl=lo(v),limit=lo(np.maximum(complete,far)),
          confirm=lo(np.maximum.reduce([pred,joint,f18,f17])),joint=lo(np.maximum(own,free)),
          supported=lo(np.maximum(pred,own)),early=lo(np.maximum(near,immediate)),hold=hi(np.minimum(pred,f18)),
          shift=change,trend=trend,gain=gain,active=change*duration,turn=change*(t>=61),reversal=down*(change<0),
          hazard=lasting-duration,lasting=duration-.5,entry=hi(complete)*(t==31),cell=pop(pred)-pop(score),
          density=np.tanh((mean-.18)*5),context=growth,spare=(change-growth)*risk,
          bound=lo(np.maximum(u,lin)),late=up*(t>=61),last=up*(t>=76),
          cutoff=down*(t<=61),early_stop=up*(t<61),close=lo(complete)*(t>=76),
          cross=lo(np.maximum(free,complete)),pressure=lo(np.maximum(free,own))*(change<0),
          uncertain_end=hi(np.minimum(near,complete))*(t>=61),retain=hi(np.minimum(pred,far)),
          lasting_gain=hi(np.minimum(complete,full))*lasting,
          smooth=d(.5*pred+.5*complete),peak=hi(complete)*haz,tilt=lo(np.maximum(pred,complete))*(haz>.3),
          strong=hi(np.minimum.reduce([long,full,complete])),slack=hi(np.minimum(free,own)),
          blend=d(.5*free+.5*pred),local=lo(np.maximum(near,complete)),risk=lo(np.maximum(pred,f18)),
          free=lo(free),open=lo(np.maximum(free,pred)),signal=hi(np.minimum(complete,own)),
          core=lo(np.maximum(pred,joint)),strict=lo(np.maximum(pred,far)),body=lo(np.maximum(pred,long)),
          base=lo(np.maximum(complete,joint)),gap=down*(p<start),peakrisk=hi(complete)*(risk>.5),
          consensus=hi(np.minimum.reduce([complete,full,far,long]))*stable,
          downraw=lo(np.maximum(pred,p)),upraw=hi(np.minimum(pred,p)),shorter=lo(np.maximum(pred,early)))
def refine(o,f,mod,rank):
    y=o['v18'];s=odds(y);c=odds(o['cut'])
    active=~(o['h']|o['extend'])
    if mod:s=s+sum(f[k]*v for k,v in mod.items())/(1+(s-c)**2)
    if rank:
        new=s+np.tanh(abs(s-c))*np.clip(sum(f[k]*v for k,v in rank.items()),-.90,.90)
        np.testing.assert_array_equal(s>=c,new>=c)
        s=new
    return np.where(active,expit(s),y)
def check(b,o,s):
    # Only metrics used to prioritize pilots. Full assessment repeats from scratch.
    v={};r=b.r;y=b.ev.y;pred=s>=b.ev.c
    for key in ['main','valid','short']:
        ap=0.;f1=0.;FP=FN=0
        for i in range(5):
            ix,_,_,t,pos=b.ev.groups[key,i]
            x=pred[ix];tp=(t&x).sum();fp=x.sum()-tp;fn=pos-tp
            f1+=2*tp/(2*tp+fp+fn);FP+=fp;FN+=fn
            p=s[ix];order=np.argsort(-p,kind='stable');ordered=p[order]
            at=np.r_[np.flatnonzero(ordered[1:]!=ordered[:-1]),len(t)-1]
            cum=t[order].cumsum()[at];ap+=np.sum(np.diff(cum,prepend=0)*cum/(1.+at))/pos
        v.update({key+'_AP':ap/5,key+'_F1':f1/5,key+'_FP':FP,key+'_FN':FN})
    return v
def screen():
    b=Research();assert b.risk is not None
    d=load18(MAIN18);rows=[]
    for j in range(6):
        o=b.features(d,j);f=signals19(o)
        def put(name,s):
            rows.append(dict(rep=d['rep'][j],name=name,**check(b,o,s)))
        put('parent',o['v18'])
        for key in f:
            put('move_'+key,refine(o,f,{key:.45},{}))
            put('rank_'+key,refine(o,f,{}, {key:.40}))
    table=pd.DataFrame(rows);write19(table,'前缀单项开发.csv')
    g=table[table.rep>=0].groupby('name').mean();g=g-g.loc['parent']
    cols=['main_AP','main_F1','main_FP','main_FN','valid_AP','valid_F1','valid_FP','valid_FN']
    for col in ['valid_AP','valid_F1']:
        print(g[g.valid_FN<=2].nlargest(8,col)[cols].round(5).to_string())
if __name__=='__main__':screen()