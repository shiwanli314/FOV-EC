"""Sequential video controller with a second, per-trajectory observation budget.
A complete video never needs any reading in another video to finish.
"""
import numpy as np
import controller
from scipy.special import logit
# Pilot population strength, indifference width, exponent of track count in priority,
# reserve response, supplemental mean allowance target and first-stage release.
OPTIONS={
  'Field':(8.,.06,.55,.08,0.,.006),
  'Priority':(8.,.06,1.,.08,0.,.006),
  'Soft':(8.,.12,.5,.08,0.,.003),
  'Hard':(6.,0.,.6,.10,0.,.010),
  'Light':(6.,.08,.65,.08,0.,.025),
  'Reserve':(8.,.04,.6,.08,.10,.006),
  'Spare':(8.,.04,.6,.08,.20,.006),
  'Sparse':(8.,.04,.6,.08,.10,.030),
  'History':(1.,.05,.5,.08,0.,.006),
  'Tracks':(8.,.10,.5,.08,0.,.0),
  'Live':(4.,.0,.85,.05,0.,.006),
  'Blind':(8.,.06,.0,.08,0.,.006),
}
class Field:
    """Recording state. One instance processes one session in arrival order."""
    def __init__(self,pilot,profile='Field'):
        self.cfg=pilot;self.profile=profile;self.hist=[];self.bank=np.array([0,0],int);self.open=False
    def start(self,n):
        if self.open or n<=0:raise ValueError('finish previous field or provide a nonempty pilot')
        self.open=True;self.n=n;self.target=None;self.last=31
        self.b=self.bank+np.array([2,2*n])
    def finish(self):
        if not self.open:raise RuntimeError('already ended')
        self.bank=self.b.copy();self.open=False
        if (self.bank<0).any():raise RuntimeError('Budget exceeds earned credit')
    def select(self,w,p):
        """Returns row indices relative to the ACTIVE subset to purchase the next 15 points."""
        p=np.asarray(p)
        if not self.open or w!=self.last or len(p)>self.n or p.ndim!=1 or not np.all((p>=0)&(p<=1)):raise ValueError('Bad checkpoint or probability')
        strength,dead,scale,feedback,save,share=OPTIONS[self.profile]
        if w==31:
            if len(p)!=self.n:raise ValueError('Pilot count changed')
            adj=lambda a,n:a*(n/20.)**scale
            x=adj(controller.value(p),self.n)
            ref=self.cfg['ref'][31]
            f=np.searchsorted(ref,x)/len(ref)
            rank=(strength*f+sum(z<=x for z in self.hist))/(strength+len(self.hist))
            self.hist.append(x)
            pressure=.5+feedback*(2.-self.bank[0])
            cutoff=max(.16,pressure)+save
            demand=4 if rank>cutoff+dead else 0 if rank<cutoff-dead else 2
            self.target=31+15*min(int(self.b[0]),demand)
        if w==self.target or self.b[1]==0 or not len(p):
            self.finish()
            return np.array([],int)
        order=np.argsort(-p,kind='stable')
        # Retain as many as possible while protecting the planned extension.
        blocks=(self.target-w)//15
        cap=min(len(p),max(1,int(self.b[1]//blocks)))
        if self.target<=61:cap=min(len(p),int(self.b[1]))
        elif w<=46 and share>0:
            mass=p[order].cumsum()
            cap=min(cap,1+int(np.searchsorted(mass,(1.-share)*mass[-1])))
        k=order[:cap]
        self.b-=np.array([1,len(k)])
        self.last=w+15
        assert min(self.b)>=0
        return k
def run(videos,read,pilot,profile,order=None):
    state=Field(pilot,profile)
    keys,first=np.unique(videos,return_index=True)
    if order is None:order=keys[np.argsort(first)]
    if len(keys)!=len(order) or set(order)!=set(keys):raise ValueError('Invalid order')
    L=np.zeros(len(videos),int);events=[]
    for v in order:
        ix=np.flatnonzero(videos==v)
        state.start(len(ix))
        for w in controller.W:
            L[ix]=w
            k=state.select(w,read(w,ix) if w!=91 else np.zeros(len(ix)))
            if not len(k):break
            ix=ix[k]
        events.append([v,state.n,w,*state.bank])
    assert int(L.sum())+15*state.bank[1]==61*len(videos)
    assert sum(e[2] for e in events)+15*state.bank[0]==61*len(keys)
    return L,events
def terminal(raw,L,vid,weights):
    """Score all trajectories with last available evidence. No hidden lookahead."""
    a=controller.features(raw,vid)
    coef=np.vstack([weights[w] for w in L])
    return controller.expit(a[:,1]+np.sum(a*coef,axis=1))
