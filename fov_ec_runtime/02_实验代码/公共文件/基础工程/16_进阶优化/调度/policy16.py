"""Budgeted observation policies with a fixed interface and only reached raw scores."""
from pathlib import Path
from functools import lru_cache
import numpy as np,sys
DIR16=Path(__file__).resolve().parent
sys.path.append(str(DIR16.parents[1]/'15_稳健优化'/'调度'))
from policy15 import Robust,get_reference,W
@lru_cache(maxsize=5)
def gains(i):
    with np.load(DIR16/f'gain_{i}.npz') as z:
        assert int(z['fold'])==i and i not in z['donors']
        return dict(z)

SIXTH={
    'reverse_bias':dict(quiet=0.,decay='rolling',floors=(0.,.002,.001,.0005),curve=(0.,.5,.2,-.3)),
}
OPTIONS=dict(SIXTH)

@lru_cache(maxsize=5)
def reference16(fold):
    return get_reference(fold)


class Schedule16(Robust):
    def __init__(self,name,i):
        super().__init__(reference16(i),'upper_limit')
        self.label=name
        cfg=OPTIONS[name] if isinstance(name,str) else name
        self.cfg=cfg
        self.floors=cfg.get('floors',self.floors)
        self.ceilings=cfg.get('ceil',self.ceilings)
        self.quiet=cfg.get('quiet',self.quiet)
        self.tau=cfg.get('tau',self.tau)
        self.inertia=cfg.get('inertia',self.inertia)
        self.local=cfg.get('local',self.local)
        self.lut=gains(i) if cfg.get('gain') else None
        self.selected_count=np.zeros(4)
        self.survivor_count=np.zeros(4)
    def select(self,w,p):
        if (not self.open or w!=self.last or np.ndim(p)!=1 or not len(p) or
            not np.isfinite(p).all() or ((p<0)|(p>1)).any()):
            raise ValueError('Invalid active probabilities')
        c=self.cfg;j=(w-31)//15
        if j==0:self.prefix(p)
        else:self.survivor_count[j-1]+=len(p)
        if w==91 or self.current.min()<=0:
            self.finish();return np.empty(0,int)
        u=p*(1.-p)
        base=u*2*np.sqrt(u)
        v=base
        if self.lut is not None:
            gain=np.interp(p,self.lut['grid'],self.lut[c['gain']][j])
            v=base+c['blend']*(gain-base)
        if c.get('skew') and (j or not c.get('late')):
            v=v*(1.+c['skew']*(p-.4))
        if 'curve' in c:v=v*(1.+c['curve'][j]*(p-.4))
        if c.get('band'):
            v=v*(1.+c['band']*(np.abs(p-.5)-.225))
        rank=v.sum()/self.ref[w,1.]
        if c.get('peak'):
            rank+=c['peak']*(4.*v.max())**c.get('maxgain',1.)
        if c.get('congest') and (j or not c.get('late')):
            rank*=((v.sum()+.5)/(5.*np.square(v).sum()+.5))**c['congest']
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
        credit=int(self.current[0])
        price=(2.-credit)/self.tau+.1*(j-1.5)+self.price_shift
        if c.get('stick') and j:
            price-=c['stick']*np.tanh(np.log((rank+.1)/(self.initial/self.scale+.1)))
        if c.get('look'):
            price-=c['look']*(1.-np.exp(-rank))*((4-j)/4.-.65)
        if c.get('protect'):
            price-=c['protect']*np.clip((credit-4.)/6.,0.,1.)*np.sin(np.pi*j/3.)
        if 'shape' in c:price+=c['shape'][j]
        if 'boost' in c:price-=c['boost']*max(0.,min(1.,(credit-3.)/3.))*np.sin(np.pi*(j+1)/5.)
        if 'cutpoint' in c and j>0:
            center=c['cutpoint']
            price+=.5*(np.mean(p>.3)-center)
        if 'refill' in c and j>0:
            held=self.current[1]/max(len(p),1.)
            price-=c['refill']*np.tanh(.15*(held-4.))*(j==2)
        if rank<np.exp(price):
            self.finish();return np.empty(0,int)
        blocks=min(credit,4-j)
        decay=c.get('decay',1.)
        if decay=='rolling':
            rho=(self.survivor_count+40.)/(self.selected_count+50.)
            need=1.+np.cumprod(rho[j:j+blocks-1]).sum()
        elif decay==1.:need=blocks
        else:need=(1.-decay**blocks)/(1.-decay)
        cap=min(len(p),max(1,int(self.current[1]//need)))
        floor=self.floors[j]
        if not j and self.quiet:
            rel=(p.sum()+1.)/((len(p)+10.)*.15)
            floor*=1.+self.quiet*max(0.,1.-rel)
        chosen=np.argsort(-v,kind='stable')[:cap]
        chosen=chosen[(p[chosen]>=floor)&(p[chosen]<=self.ceilings[j])]
        if not len(chosen):
            self.finish();return chosen
        self.selected_count[j]+=len(chosen)
        self.current-=np.array([1,len(chosen)])
        self.last=w+15
        return chosen

def choose16(label,fold):
    return Schedule16(label,fold)
