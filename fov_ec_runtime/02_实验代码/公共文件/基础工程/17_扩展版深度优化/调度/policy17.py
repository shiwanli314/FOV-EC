"""Field policy for the extended endpoint model. No data beyond a purchased score vector."""
from pathlib import Path
import sys
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'16_进阶优化'/'调度'))
from policy16 import Schedule16,choose16,SIXTH
BASE='reverse_bias'
FOURTH={}
FIFTH={}
OPTIONS={'v16':{}}
class Schedule17(Schedule16):
    def __init__(self,label,fold):
        super().__init__(BASE,fold)
        self.label=label
        self.c=OPTIONS[label] if isinstance(label,str) else label
    def select(self,w,p):
        if (not self.open or w!=self.last or np.ndim(p)!=1 or not len(p) or
            not np.isfinite(p).all() or ((p<0)|(p>1)).any()):
            raise ValueError('Invalid active probabilities')
        c=self.c;j=(w-31)//15
        if j==0:self.prefix(p)
        else:self.survivor_count[j-1]+=len(p)
        if w==91 or self.current.min()<=0:
            self.finish();return np.empty(0,int)
        u=p*(1.-p)
        v=u*2*np.sqrt(u)
        v=v*(1.+self.cfg['curve'][j]*(p-.4))
        credit=int(self.current[0])
        rho=(self.survivor_count+40.)/(self.selected_count+50.)
        if 'tilt' in c:v=v*(1+c['tilt']*(p-.35))
        if 'count' in c:v=v*np.maximum(.00001,u/.16)**c['count']
        if 'cost' in c:v=v*(1+c['cost']*np.exp(-((p-.20)/.14)**2))
        rank=v.sum()/self.ref[w,1.]
        if 'drop' in c:rank*=np.exp(c['drop']*(.83-rho[j]))
        if 'density' in c:rank*=((len(p)+4.)/(self.size+4.))**c['density']
        if 'peak' in c:rank*=np.exp(c['peak']*(v.max()/.25-.70))
        if j==0:
            self.scale=(self.cumulative+8)/(self.videos+8)
            self.cumulative+=rank
            self.videos+=1
            self.initial=rank
        rank/=max(self.scale,1.e-8)
        if j:
            rank=(1.-self.local)*rank+self.local*np.sqrt(rank*self.initial/self.scale)
        if self.previous is not None:rank=(1.-self.inertia)*rank+self.inertia*self.previous
        self.previous=rank
        price=(2.-credit)/self.tau+.1*(j-1.5)+self.price_shift
        if j==0 and 'entry' in c:price+=c['entry']
        if j>=2 and 'late' in c:price+=c['late']
        if 'stage' in c:price+=c['stage']*(j-1.5)
        if 'bank' in c:price+=c['bank']*np.tanh(.2*(self.current[1]/len(p)-credit))
        if 'yield_shift' in c and j:
            actual=(len(p)+8)/(self.size+12.)
            expected=np.prod(rho[:j])
            price+=c['yield_shift']*np.tanh(4.*(actual-expected))
        if 'mass' in c:
            delta=(v.sum()+.3)/(len(p)+5.)
            price+=c['mass']*np.tanh(np.log(delta/.052))
        if 'feedback' in c:
            price+=c['feedback']*np.tanh((credit-5)/6.)
        if 'catchup' in c:
            price+=c['catchup']*max(0.,min(1.,(credit-8)/8.))
        if 'scarce' in c:
            price+=c['scarce']*max(0.,min(1.,(6-credit)/6.))
        if 'later' in c:price+=c['later']*(j==3)
        if 'late_dyn' in c:price+=c['late_dyn']*(j==3)*min(1.,2./credit)
        if 'fall' in c and j:
            price+=c['fall']*np.tanh(np.log((rank+.1)/(self.initial/self.scale+.1)))
        if isinstance(self.label,dict) or self.label in FOURTH or self.label in FIFTH:
            density=(v.sum()+.26)/(len(p)+5.)
            effect=np.tanh(np.log(density/.052))
            if j==c.get("window"):
                if 'discount' in c:price-=c['discount']*effect
                if 'protect' in c:price-=c['protect']*min(0.,effect)
            if 'dense' in c:price-=c['dense']*max(0.,effect)
            if 'compact' in c:price-=c['compact']*min(0.,effect)
            if 'loose' in c:price-=c['loose']*effect*min(1.,credit/6.)
            if 'earlier' in c and j<=1:price-=c['earlier']*effect
            if 'subtle' in c and j>=2:price-=c['subtle']*effect
            if 'anchor' in c and j>0:price-=c['anchor']*effect
            if 'uncertain' in c:
                rate=((p>=.10)&(p<.75)).mean()
                price-=c['uncertain']*(rate-.30)
            if 'sparse' in c:
                pressure=.9-np.mean(p<.08)
                price-=c['sparse']*(pressure-.25)
        if rank<np.exp(price):
            self.finish();return np.empty(0,int)
        blocks=min(credit,4-j)
        need=1.+np.cumprod(rho[j:j+blocks-1]).sum()
        if 'conservation' in c:need=max(1.,1.+(need-1.)*(1.+c['conservation']))
        if 'extra' in c:need=max(1.,need*(1.-c['extra']*j/3.))
        if 'priority' in c:v=v*np.exp(c['priority']*(p-.4))
        cap=min(len(p),max(1,int(self.current[1]//need)))
        floor=c.get("cuts",self.floors)[j]
        chosen=np.argsort(-v,kind='stable')[:cap]
        chosen=chosen[(p[chosen]>=floor)&(p[chosen]<=c.get("upper",self.ceilings[j]))]
        if not len(chosen):
            self.finish();return chosen
        self.selected_count[j]+=len(chosen)
        self.current-=np.array([1,len(chosen)])
        self.last=w+15
        return chosen
def choose17(label,fold):return Schedule17(label,fold)
