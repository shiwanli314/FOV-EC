"""Online field-level scheduling pilots. Upstream selectors and their options stay intact."""
from pathlib import Path
from contextlib import contextmanager
import os,sys
for tag in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[tag]='1'
D=Path(__file__).resolve().parent
P=D.parents[1]
sys.path.insert(0,str(P))
sys.path.insert(0,str(P/'调度'))
import numpy as np
from policy19 import Offer19,OPTIONS19
from replay19 import OPTIONS
import replay19

PILOTS={
    'gate_demand6':dict(bank=('demand',6.),spec=dict(priority=-.25)),
}
class Adaptive20(Offer19):
    def __init__(self,c,fold):
        self.c=c
        spec=dict(OPTIONS19['fresh_next'])
        spec.update(c.get('spec',{}))
        super().__init__(spec,fold)
        if 'floors' in c:self.floors=c['floors']
        if 'ceils' in c:self.ceilings=c['ceils']
    def prefix(self,p):
        super().prefix(p)
        self.base_shift=self.price_shift
        self.first=p.mean()
        self.init_mass=self.history[-1][0]
        self.price_shift=self.price(0,p)
    def price(self,j,p):
        c=self.c;v=self.base_shift
        credit=int(self.current[0])
        n=len(p)
        if 'save' in c:v+=c['save']*max(0,1-credit/10)*min(1,72/self.size)
        if 'flow' in c:v+=c['flow']*max(0,1-(self.videos/15))
        if 'relief' in c:v-=c['relief']*np.clip((self.videos-20)/25,0,1)*min(1,credit/8)
        if 'history' in c:v+=c['history']*np.clip(np.log(72/(self.population/len(self.history)+1)),-.35,1.)
        if 'bright' in c:v-=c['bright']*np.tanh(np.log((self.first+.02)/.18))
        if 'steady' in c:v+=c['steady']*np.clip(np.log((p.mean()+.025)/(self.first+.025)),-1,1)
        if 'late' in c:v-=c['late']*float(j>=2)*min(1,credit/4.)
        if 'appetite' in c:v+=c['appetite']*np.tanh(self.init_mass-1.)
        if 'spare' in c:v-=c['spare']*np.tanh((self.current[1]/max(n,35.)-credit)*.2)
        if 'retain' in c:v+=c['retain']*(credit<8-j and self.size<72)
        if 'rising' in c:v+=c['rising']*min(1,max(0,1-(self.population/len(self.history))/72))
        if 'variance' in c:v-=c['variance']*np.tanh(np.log((np.mean(4*p*(1-p))+.01)/.2))
        return v
    def select(self,w,p):
        if 31<w<91:self.price_shift=self.price((w-31)//15,p)
        if w==91 and 'bank' in self.c:
            config=self.c['bank']
            mode,t=config
            mass=np.sum((4*p*(1-p))**1.5)
            c=int(self.current[0])
            need=t
            if mode=='step':need=2+max(0,4-c)*t
            if mode=='demand':need=t*np.sqrt(len(p)/24)
            if mode=='size':mass=len(p)
            if mode=='broad':mass=np.sum((4*p*(1-p))**.5)
            if mode=='high':mass=np.sum(p*(4*p*(1-p))**.5)
            OPTIONS[self.arm20]['credit']=0 if mass>=need else 3
        if w==91 and 'breakout' in self.c:
            c=self.c['breakout']
            mass=np.sum((4*p*(1-p))**1.5)
            OPTIONS[self.arm20]['credit']=0 if mass>=c else 3
        return super().select(w,p)

def create20(label,fold):
    a=Adaptive20(PILOTS[label],fold)
    a.arm20=label
    return a
@contextmanager
def bind20():
    old=replay19.session19
    def session(name,fold):
        if name not in PILOTS:return old(name,fold)
        return create20(name,fold)
    tmp=dict(OPTIONS)
    live=sys.modules.get('live19')
    oldlive=getattr(live,'session19',None)
    try:
        replay19.session19=session
        if oldlive is not None:live.session19=session
        for name,params in PILOTS.items():OPTIONS[name]=params.get('end',dict(credit=3,minval=2.,limit=.01))
        yield
    finally:
        if oldlive is not None:live.session19=oldlive
        replay19.session19=old;OPTIONS.clear();OPTIONS.update(tmp)
