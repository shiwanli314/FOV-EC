"""Online policy. The only current inputs are the active trajectory probabilities."""
from pathlib import Path
import sys,numpy as np
ROOT19=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT19/'16_进阶优化'/'调度'))
from policy16 import Schedule16
BASE='reverse_bias'
OPTIONS19={
    'fresh_next':dict(surplus=.4,mode='low',end=dict(credit=3,minval=2.,limit=.01)),
}
def extra19(name):
    cfg=OPTIONS19[name] if isinstance(name,str) else name
    return cfg.get('end',dict(credit=3,minval=2.))
class Offer19(Schedule16):
    def __init__(self,name,fold):
        super().__init__(BASE,fold)
        self.details=OPTIONS19[name] if isinstance(name,str) else name
    def select(self,w,p):
        if (not self.open or w!=self.last or np.ndim(p)!=1 or not len(p) or
            not np.isfinite(p).all() or ((p<0)|(p>1)).any()):
            raise ValueError('Invalid active probabilities')
        c=self.details;j=(w-31)//15
        if j==0:self.prefix(p)
        else:self.survivor_count[j-1]+=len(p)
        if w==91 or self.current.min()<=0:
            self.finish();return np.empty(0,int)
        u=p*(1.-p)
        v=u*2*np.sqrt(u)*(1.+self.cfg['curve'][j]*(p-.4))
        if 'tilt' in c:v*=1.+c['tilt']*(p-.4)
        if 'narrow' in c:v*=np.maximum(.001,u/.16)**c['narrow']
        credit=int(self.current[0]);track=int(self.current[1])
        rho=(self.survivor_count+40.)/(self.selected_count+50.)
        rank=v.sum()/self.ref[w,1.]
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
        if 'reach' in c:price+=c['reach']*(j==2)
        if 'anchor' in c:price+=c['anchor']*(j==0)
        if 'tail' in c:price+=c['tail']*(j==3)
        if 'stride' in c:price+=c['stride']*(j-1.5)
        if 'slope' in c:price+=c['slope']*(2-credit)/self.tau
        if 'cost' in c:price+=c['cost']*np.tanh((track/len(p)-credit)/3.)
        spare=credit-(8-j)
        if 'scarce' in c:price+=c['scarce']*max(0.,1.-credit/6.)
        if 'peak' in c:price+=c['peak']*np.tanh(np.log((v.sum()+.26)/(len(p)+5.)/.052))
        if 'target' in c:price+=c['target']*np.tanh(np.log((rank+.1)/(self.initial/self.scale+.1)))
        if 'defend' in c:price+=c['defend']*(j>=2)*(spare<0)
        if 'reward' in c:price+=c['reward']*(j>=2)*(spare>=0)
        if 'premium' in c:price+=c['premium']*(spare>=0)
        if 'retain' in c:price+=c['retain']*(spare<0)
        if 'wealth' in c:price+=c['wealth']*np.clip((spare-3)/6.,0.,1.)
        if 'risk' in c:price+=c['risk']*(j>=2)*np.tanh(np.log((v.sum()+.26)/(len(p)+5.)/.052))
        if 'temper' in c:
            rule=c['condition']
            if rule=='early':factor=float(j<2)
            if rule=='late':factor=float(j>=2)
            if rule=='small':factor=min(1.,50./len(p))
            if rule=='active':factor=min(1.,len(p)/80.)
            if rule=='fade':factor=min(1.,max(0.,(credit-4.)/4.))
            if rule=='recover':factor=1.-min(1.,max(0.,(credit-5.)/5.))
            if rule=='safe':factor=min(1.,max(0.,(self.initial/self.scale-.35)/.8))
            if rule=='deficit':factor=min(1.,max(0.,(track/len(p)-credit)/4.))
            price-=c['temper']*(2.-credit)/self.tau*factor
        if 'surplus' in c and spare>=0:
            mode=c['mode']
            if mode=='all':g=1.
            if mode=='first':g=float(j==0)
            if mode=='second':g=float(j<=1)
            if mode=='lift':g=min(1.,spare/3.)
            if mode=='history':g=min(1.,max(0.,(1.-self.initial/self.scale)*2.))
            if mode=='fall':g=min(1.,max(0.,(1.-rank)*2.))
            if mode=='momentum':g=min(1.,max(0.,(2.-rank)*.5))
            if mode=='bound':g=min(1.,35./len(p))
            if mode=='low':g=min(1.,.035/(v.mean()+.001))
            if mode=='hold':g=float(spare<=4)
            price+=c['surplus']*g
        if 'mass' in c:price-=c['mass']*np.tanh(np.log((v.sum()+.26)/(len(p)+5.)/.052))
        if rank<np.exp(price):
            self.finish();return np.empty(0,int)
        blocks=min(credit,4-j)
        need=1.+np.cumprod(rho[j:j+blocks-1]).sum()
        if 'rescue' in c:need=1.+(1.-c['rescue'])*(need-1.)
        if c.get('horizon'):need=1.
        if 'extra' in c and credit>4-j+3:need+=c['extra']*np.prod(rho[j:])
        cap=min(len(p),max(1,int(track//need)))
        priority=v*np.exp(c["priority"]*(p-.4)) if "priority" in c else v
        ordered=np.argsort(-priority,kind='stable')
        chosen=ordered[:cap]
        chosen=chosen[(p[chosen]>=self.floors[j])&(p[chosen]<=self.ceilings[j])]
        if not len(chosen):self.finish();return chosen
        self.selected_count[j]+=len(chosen)
        self.current-=np.array([1,len(chosen)])
        self.last=w+15
        return chosen
def choose19(name,fold):return Offer19(name,fold)
def factory19(name):return lambda ignored,fold:choose19(name,fold)
