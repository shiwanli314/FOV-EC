"""Changes to spending and priorities at reached checkpoints only."""
from pathlib import Path
import sys,os
from contextlib import contextmanager
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
D=Path(__file__).resolve().parent
U=D.parents[1]/'20_顺序优化'
sys.path.insert(0,str(U))
from frozen20 import bind20,POLICY20
from sched20 import Adaptive20,PILOTS,OPTIONS19,OPTIONS,replay19,np
import sched20

BANK={
    'guard21':dict(limit=.007,damp=.7),
}
class Offer21(Adaptive20):
    def __init__(self,tag,fold):
        self.options21=BANK[tag]
        super().__init__(dict(spec=dict({'priority':-.25},**self.options21.get('spec',{}))),fold)
        self.arm20=tag
    def price(self,j,p):
        v=super().price(j,p)
        c=self.options21
        if 'incline' in c:
            kind,value=c['incline'];credit=self.current[0]
            if kind=='high':weight=float(np.mean(p)>.18)
            if kind=='low':weight=float(np.mean(p)<.1)
            if kind=='late':weight=float(j>=2 and credit<=3)
            if kind=='early':weight=float(j<2 and credit<=4)
            if kind=='front':weight=float(j<2 and credit>6)
            if kind=='marginal':weight=float(j==2 and credit<=2)
            if kind=='dense':weight=float(self.size>=90 and credit<=4)
            if kind=='stress':weight=float(self.size>100 and credit<=2)
            v+=value*weight
        return v
    def select(self,w,p):
        c=self.options21;j=(w-31)//15;budget=int(self.current[0])
        if 'sequence' in c and j<4:self.details['priority']=c['sequence'][j]
        if w==91:
            u=4*p*(1-p)
            # Prefer decisive additional observations when several prefixes could be rescued.
            exponent=c.get('power',1.5)
            mass=np.sum(u**exponent*np.exp(c.get('bias',0.)*(p-.4)))*((exponent+1)/2.5)**.65
            threshold=c.get('bar',6.)*(len(p)/24.)**c.get('price',.5)
            if 'low' in c:mass=(u**1.5*(1+(p<c['low']))).sum()
            if 'damp' in c:threshold+=c['damp']*(2-budget)
            if 'assist' in c:threshold*=np.exp(c['assist']*(self.first-.15))
            if 'breadth' in c:threshold+=c['breadth']*np.tanh(np.log((self.size+1.)/72))
            OPTIONS[self.arm20]['credit']=0 if mass>=threshold else 3
            OPTIONS[self.arm20]['limit']=c.get('limit',.01)
            OPTIONS[self.arm20]['minval']=c.get('minval',2.) if budget>=c.get('surplus',0) else 2.
        return super().select(w,p)
@contextmanager
def bind21():
    with bind20():
        old=replay19.session19
        live=sys.modules.get('live19')
        oldlive=getattr(live,'session19',None)
        def session(label,fold):
            return Offer21(label,fold) if label in BANK else old(label,fold)
        try:
            replay19.session19=session
            if oldlive is not None:live.session19=session
            for label in BANK:OPTIONS[label]=dict(credit=3,limit=.01,minval=2.)
            yield
        finally:
            replay19.session19=old
            if oldlive is not None:live.session19=oldlive
