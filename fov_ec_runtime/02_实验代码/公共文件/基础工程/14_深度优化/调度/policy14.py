"""Online scheduler. The only inputs are the active scores at a paid checkpoint and the number of registered tracks."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]/'01_实验代码'))
import numpy as np
from enhanced.delayed import Select,get_reference,W

_rescue=(.0005,.002,.001,.0005)
_ceil=(1.,1.,.995,.99)
VARIANTS={
    'mass_local':{},
    'soft55_25':dict(floors=_rescue,quiet=25.0,ceilings=_ceil,initial_only=True,tau=5.5),
}
class Schedule(Select):
    def __init__(self,ref,name):
        super().__init__(ref)
        c=VARIANTS[name] if isinstance(name,str) else name
        self.style=name
        self.floors=c.get('floors',(.0005,.005,.005,.005))
        self.ceilings=c.get('ceilings',(1.,)*4)
        self.tau=c.get('tau',5.)
        self.pow_n=c.get('pow_n',0.)
        self.skew=c.get('skew',0.)
        self.late=c.get('late',False)
        self.slope=c.get('slope',1.)
        self.shape=c.get('shape',(0.,0.,0.,0.))
        self.protect=c.get('protect',0.)
        self.floor_credit=c.get('floor_credit',0.)
        self.local=c.get('local',.35)
        self.inertia=c.get('inertia',.25)
        self.pseudo=8.
        self.quiet=c.get('quiet',0.)
        self.initial_only=c.get('initial_only',False)
        self.dense=c.get('dense',0.)
        self.active=c.get('active',0.)
    def select(self,w,p):
        p=np.asarray(p)
        if (not self.open or w!=self.last or p.ndim!=1 or len(p)==0 or
            not np.isfinite(p).all() or ((p<0)|(p>1)).any()):
            raise ValueError('Invalid checkpoint')
        if w==W[-1] or self.current.min()<=0:
            self.finish();return np.empty(0,int)
        j=(w-31)//15
        v=p*(1.-p)
        value=v*2*np.sqrt(v)
        if self.skew and (not self.late or j>0):
            value*=1.+self.skew*(p-.4)
        rank=value.sum()/self.ref[w,1.]
        rank*=(self.size/72.)**self.pow_n
        if w==W[0]:
            self.scale=(self.cumulative+self.pseudo)/(self.videos+self.pseudo)
            self.cumulative+=rank
            self.videos+=1
            self.initial=rank
        rank/=max(self.scale,1e-8)
        if w>W[0]:
            rank=(1.-self.local)*rank+self.local*np.sqrt(rank*self.initial/self.scale)
        if self.previous is not None:
            rank=(1.-self.inertia)*rank+self.inertia*self.previous
        self.previous=rank
        credit=int(self.current[0])
        price=(2.-credit)/self.tau+.1*(j-1.5)+self.shape[j]
        if self.protect:
            price+=self.protect*max(0.,1.-credit/4.)
        if self.floor_credit:
            price+=max(0.,self.floor_credit-credit)/self.tau
        if rank**self.slope<np.exp(price):
            self.finish();return np.empty(0,int)
        blocks=min(credit,4-j)
        cap=min(len(p),max(1,int(self.current[1])//blocks))
        chosen=np.argsort(-value,kind='stable')[:cap]
        floor=self.floors[j]
        if self.quiet or self.dense or self.active:
            rel=(p.sum()+1.)/((len(p)+10.)*.15)
            if self.quiet and (not self.initial_only or j==0):floor*=1.+self.quiet*max(0.,1.-rel)
            if self.dense:floor*=1.+self.dense*max(0.,rel-1.)
            if self.active:floor*=np.clip(rel**self.active,.20,6.)
        chosen=chosen[(p[chosen]>=floor)&(p[chosen]<=self.ceilings[j])]
        if not len(chosen):
            self.finish();return chosen
        self.current-=np.array([1,len(chosen)])
        self.last=w+15
        return chosen
def choose14(name,i):
    return Schedule(get_reference(i),name)
