"""Study selectors. No identities, hidden endpoints, labels or future frames in decisions."""
from pathlib import Path
import numpy as np
from enhanced.delayed import Select,W

CONFIG = {
    'control': dict(),
    'mass_local': dict(shape='mass', tilt=-.1, local=.35, trim=.0005),
}
FIRST = list(CONFIG)
class Adaptive(Select):
    """A session is reset at each specimen. Caller supplies its training-fold reference only."""
    def __init__(self,ref,config='control',fold=None):
        super().__init__(ref)
        c=CONFIG[config] if isinstance(config,str) else config
        self.style=config
        self.inertia=c.get('inertia',.25)
        self.prior=c.get('prior',8.)
        self.tau=c.get('tau',5.)
        self.tilt=c.get('tilt',0.)
        self.floor=c.get('floor',.005)
        self.ceiling=c.get('ceiling',1.)
        self.price_target=c.get('target',2.)
        self.shape=c.get('shape','default')
        self.innovation=c.get('innovation',0.)
        self.trim=c.get('trim',0.)
        self.taper=c.get('taper',False)
        self.history=c.get('history','default')
        self.local=c.get('local',0.)
        self.smooth=1.
        self.past=None
        if self.shape in ('move','cross','long'):
            # Only index the proper training fold's fitted constants.
            with np.load(Path(__file__).resolve().parent/f'lookup_{fold}.npz') as d:
                self.lookup={w:d[self.shape+str(w)] for w in W[:-1]}
    def value(self,p,w):
        v=p*(1.-p)
        if self.shape=='positive':return v*(.50+p)
        if self.shape=='balance':return v*(1.40-p)
        if self.shape=='entropy':
            a=p.clip(1.e-9,1.-1.e-9)
            return (-a*np.log(a)-(1-a)*np.log1p(-a))*.30
        if self.shape=='mass':return v*2*np.sqrt(v)
        if self.shape=='mild':return v*(4*v)**.25
        if self.shape=='strong':return v*4*v
        if self.shape in ('move','cross','long'):
            grid,y=self.lookup[w]
            return .5*v + .5*np.interp(p,grid,y)
        return v
    def select(self,w,p):
        p=np.asarray(p)
        if (not self.open or w!=self.last or p.ndim!=1 or len(p)==0 or
                not np.isfinite(p).all() or ((p<0)|(p>1)).any()):
            raise ValueError('Unreached window or invalid probabilities')
        if w==W[-1] or self.current.min()<=0:
            self.finish();return np.empty(0,int)
        val=self.value(p,w)
        rank=val.sum()/self.ref[w,1.]
        if w==W[0]:
            self.scale=(self.cumulative+self.prior)/(self.videos+self.prior)
            if self.history=='robust':
                self.scale=self.scale**2
                self.cumulative+=np.sqrt(rank)
            elif self.history=='running':
                self.scale=self.smooth
                self.smooth=.90*self.smooth+.10*rank
            else:self.cumulative+=rank
            self.videos+=1
            self.start_rank=rank
            self.past=None
        rank/=max(self.scale,1e-8)
        if self.local and w>W[0]:
            # Current field's evidence gets priority only when supported at two checkpoints.
            rank=(1.-self.local)*rank+self.local*np.sqrt(rank*self.start_rank/self.scale)
        if self.past is not None and self.innovation:
            rank+=self.innovation*(rank-self.past)
        self.past=rank
        if self.previous is not None:
            rank=(1-self.inertia)*rank+self.inertia*self.previous
        self.previous=rank
        # Positive tilt values prefer finishing longer observations of informative fields.
        price=np.exp((self.price_target-self.current[0])/self.tau-self.tilt*((w-31)/15.-1.5))
        if rank<price:
            self.finish();return np.empty(0,int)
        blocks=min(int(self.current[0]),(W[-1]-w)//15)
        cap=min(len(p),max(1,int(self.current[1])//blocks))
        chosen=np.argsort(-val,kind='stable')[:cap]
        if w>W[0]:
            floor=self.floor*(.5**((w-46)/15.) if self.taper else 1.)
            chosen=chosen[(p[chosen]>=floor)&(p[chosen]<=self.ceiling)]
        elif self.trim:
            chosen=chosen[p[chosen]>=self.trim]
        if not len(chosen):
            self.finish();return chosen
        self.current-=np.array([1,len(chosen)])
        self.last=w+15
        return chosen
