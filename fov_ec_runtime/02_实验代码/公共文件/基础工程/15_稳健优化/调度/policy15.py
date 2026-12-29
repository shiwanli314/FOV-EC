"""Sequential split of field and trajectory budgets using purchased scores only."""
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]/'14_深度优化'/'调度'))
from policy14 import Schedule,get_reference,W,np

_primary=dict(density=1.5,side=1,positive=.9,power=1.5)
VARIANTS={
    'upward_full':dict(_primary),
    'upper_limit':dict(_primary,upper=.30),
}
class Robust(Schedule):
    def __init__(self,ref,name):
        c=VARIANTS[name] if isinstance(name,str) else name
        super().__init__(ref,dict(floors=(.0005,.002,.001,.0005),quiet=c.get('quiet',25.),
            ceilings=(1.,1.,.995,.99),initial_only=True,tau=c.get('tau',5.5)))
        self.style=name;self.params=c
        self.history=[];self.population=0
        self.response=0.
    def prefix(self,p):
        # Estimate historical scale before mutating the running state.
        c=self.params
        n=len(p);v=p*(1.-p)
        mass=(v*2*np.sqrt(v)).sum()/self.ref[31,1.]
        base=(self.cumulative+8.)/(self.videos+8.)
        anchor=72.
        logn=np.log((n+8.)/(anchor+8.))
        count=len(self.history)
        baseline=(self.population+8*anchor)/(count+8)
        self.price_shift=0.
        m=base
        if c.get('pool'):
            # Blend with an informative unit prior for field difficulty.
            m=m**(1.-c['pool'])
        if c.get('density'):
            # Hold the expected registration count near the training reference.
            m*=((anchor+8.)/(baseline+8.))**c['density']
        if c.get('rg'):
            m*=((n+8.)/(anchor+8.))**c['rg']
        if c.get('robust'):
            upper=1.+c['robust']
            m=(sum(min(upper,a) for a,b in self.history)+8.)/(count+8)
        if c.get('recent'):
            recent=self.history[-8:]
            prior=(sum(a for a,b in recent)+2*base)/(len(recent)+2)
            m*=(prior/base)**c['recent']
        if c.get('groups'):
            weight=total=0.
            for a,b in self.history:
                k=np.exp(-abs(logn-b))
                weight+=k;total+=k*a
            m*=((total+4*base)/(weight+4)/base)**c['groups']
        if count:
            window=self.history[-4:]
            pre=sum(b for a,b in window)/len(window)
            long=sum(b for a,b in self.history)/count
            shift=pre-long
            shift+=.20*(logn-pre)
            if c.get('drift'):
                if c.get('clip')=='buy':shift=min(0.,shift)
                if c.get('clip')=='save':shift=max(0.,shift)
                self.price_shift+=c['drift']*np.clip(shift,-.8,.8)
            if c.get('trend'):
                recent=self.history[-8:]
                k=len(recent)//2
                if k>0:
                    u=(sum(b for a,b in recent[-k:])-sum(b for a,b in recent[:k]))/k
                    self.price_shift+=c['trend']*np.clip(u,-.6,.6)
            if c.get('change'):self.price_shift+=c['change']*np.clip(pre,-1.,1.)*(-1.)
            if c.get('gap'):self.price_shift+=c['gap']*np.clip(logn-pre,-1.,1.)
        delta=np.log(max(1e-9,m)/base)
        if c.get('side')==1:delta=min(0.,delta)
        if c.get('side')==-1:delta=max(0.,delta)
        if c.get('cut'):delta=np.sign(delta)*max(0.,abs(delta)-c['cut'])
        if c.get('adapt'):
            # Linear drift confidence from changes in registration count. No schedule labels or future counts.
            recent=[b for a,b in self.history[-10:]]+[logn]
            factor=0.
            if len(recent)>=6:
                y=np.asarray(recent);x=np.arange(len(y));x=x-x.mean();y=y-y.mean()
                r2=float(x@y)**2/((x@x)*(y@y)+1e-10)
                factor=np.clip((r2-c['adapt'])/(1.-c['adapt']),0.,1.)
            self.response=max(c.get('linger',0.)*self.response,factor)
            delta*=self.response
        if c.get('positive'):
            recent=[b for a,b in self.history[-11:]]+[logn]
            if len(recent)>=7:
                y=np.asarray(recent)
                x=np.arange(len(y));x=x-x.mean();y=y-y.mean()
                trend=float(x@y)/np.sqrt((x@x)*(y@y)+1e-10)
                trigger=np.clip((trend-c['positive'])/(1.-c['positive']),0,1)
                self.response=max(c.get('linger',0.)*self.response,trigger)
                delta+=c.get('power',1.)*self.response*max(0.,np.log((anchor+8.)/(baseline+8.)))
        if c.get('clearance'):
            extra=self.current[1]/n
            self.quiet=25./(1.+c['clearance']*max(0.,extra-2.))
        if delta<0.:
            if c.get('activity'):delta*=min(1.,mass/c['activity'])
            if c.get('expected'):delta*=min(1.,p.sum()/c['expected'])
            if c.get('support'):delta*=min(1.,c['support']/base)
            if c.get('age'):delta*=min(1.,count/c['age'])
            if c.get('limit'):delta*=min(1.,self.current[0]/c['limit'])
            if c.get('react'):delta*=min(1.,(self.current[1]/n)/c['react'])
            if c.get('upper'):delta=max(-c['upper'],delta)
            if c.get('dead') and delta>-c['dead']:delta=0.
        self.price_shift+=delta
        self.history.append((mass,logn));self.population+=n
    def select(self,w,p):
        if w==31:self.prefix(p)
        c=self.params;credit=self.current[0];shift=self.price_shift
        if c.get('feedback'):
            debt=np.log((self.current[1]+1.)/(self.size+1.))-np.log(max(credit,1))
            shift-=c['feedback']*np.clip(debt,-1.,1.)
        if c.get('credit'):
            shift-=c['credit']*np.clip(self.current[1]/max(1,self.population)-.3,-.5,1.)
        if c.get('reuse'):
            shift-=c['reuse']*max(0.,credit-3.)/3.
        self.shape=(shift,)*4
        return super().select(w,p)
def choose15(name,i):
    return Robust(get_reference(i),name)
