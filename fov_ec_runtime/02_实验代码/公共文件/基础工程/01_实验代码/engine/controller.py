"""Causal whole-field observation with two independent non-borrowing balances.
The state contains only pilot risks of COMPLETED recordings and earned credit.
It is reset at each new specimen/session. No total # videos is needed.
"""
import numpy as np
from scipy.special import expit, logit
W=(31,46,61,76,91)
PROFILES={
    'Base':(.20,.38,.55,.65),
    'Save':(.25,.42,.62,.76),
    'Compact':(.25,.38,.55,.60),
    'Late':(.08,.40,.61,.74),
    'Selective':(.29,.46,.69,.84),
    'Flat':(.30,.39,.50,.55),
    'NoHistory':(.20,.38,.55,.65),
    'Cap61':(.10,.24,1.1,1.1),
    'Fixed':(-1.,-1.,1.1,1.1),
    'Greedy':(.14,.30,.41,.50),
    'Stress':(.35,.54,.73,.89),
}
def motion(p):
    """A rotation-free, low-latency linear pilot. Input x,y in native pixels."""
    z=p[...,0]+1j*p[...,1];z=z-z[:,:1]
    t=z.shape[1]-1
    u=np.diff(z,axis=1);s=abs(u);m=lambda x:x.mean(1)
    r=abs(z);peak=r.max(1);end=r[:,-1]
    v=m(s);d=peak/t;rad=end/t;L=.32*v-d
    f=[v,d,rad,L,peak/(v*t+.1),v-d,abs(u).std(1),m(s==0),m(abs(np.diff(u,axis=1))),
       m(s[:,-10:]),m(u.real**2+u.imag**2),v**2,d**2,L**2,d*v,v*rad,rad**2,
       np.minimum(v-1.35,0.),np.minimum(L,0.),np.maximum(d-.32,0.)]
    cs=np.pad(z.cumsum(1),((0,0),(1,0)))
    for k in (3,7,14):
        a=(cs[:,k:]-cs[:,:-k])/k
        dv=np.diff(a,axis=1)
        radius=abs(a-a[:,:1]);mx=radius.max(1)
        growth=(mx-radius[:,:-7].max(1))/7
        final=radius[:,-1]
        tail=(a[:,-1]-a[:,-8])/7;w=m(abs(dv))
        root=mx/(t-k+1)
        f.extend([w,v-w,root,final/(t-k+1),abs(tail),growth,(mx-final)/t,
                  m(abs(np.diff(dv,axis=1))),m(abs(z[:,k:]-z[:,:-k]))/k,
                  .32*v-root,root**2,v*w,(.32*v-root)**2,abs(a[:,0])])
    return np.column_stack(f)
def fit_pilot(x,y):
    mu=x.mean(0);sd=x.std(0).clip(1.e-6)
    x=np.clip((x-mu)/sd,-5.,5.)
    a=np.column_stack([np.ones(len(x)),x])
    b=np.zeros(a.shape[1]);reg=10*np.eye(len(b));reg[0,0]=.05
    for _ in range(40):
        p=expit(a@b)
        d=np.linalg.solve((a.T*(p*(1-p)))@a+reg,a.T@(p-y)+reg@b)
        b-=d/max(1.,abs(d).max()/2.)
        if abs(d).max()<1e-8:break
    return (mu,sd,b)
def quick(x,model):
    mu,sd,b=model
    return expit(np.clip((x-mu)/sd,-5,5)@b[1:]+b[0])
def value(p):
    return float(np.mean(p*(1.-.60*p)))
def fit(x,y,group,videos):
    """All arrays already sliced to the fitting boars. Cross-fit pilot quantiles."""
    cfg={'models':{},'ref':{}}
    for w in W[:-1]:
        pred=np.empty(len(y));cfg['models'][w]=fit_pilot(x[w],y)
        for j in np.unique(group):
            v=group==j
            pred[v]=quick(x[w][v],fit_pilot(x[w][~v],y[~v]))
        cfg['ref'][w]=np.sort([value(pred[vid==videos]) for vid in np.unique(videos)])
    return cfg
def save_pilot(path,cfg):
    ar={}
    for w in W[:-1]:
        ar['r'+str(w)]=cfg['ref'][w]
        for k,u in enumerate(cfg['models'][w]):ar[f'x{w}_{k}']=u
    np.savez_compressed(path,**ar)
def load_pilot(path):
    with np.load(path,allow_pickle=False) as f:
        return {'ref':{w:f['r'+str(w)] for w in W[:-1]},'models':{w:tuple(f[f'x{w}_{j}'] for j in range(3)) for w in W[:-1]}}
class Serial:
    """One specimen session. A credit unit buys one further 15-point block.
    Always allow 61 observations on each new video. Spending beyond 61 requires
    both prior video savings and prior trajectory savings, never future credit.
    """
    def __init__(self,pilot,profile='Base'):
        self.cfg=pilot;self.profile=profile
        self.cuts=PROFILES[profile]
        self.bank=np.zeros(2,dtype=np.int64);self.history=[]
        self.pending=None
    def start(self,n):
        if self.pending is not None:raise RuntimeError('Previous recording still open')
        if n<1:raise ValueError('No track with a full pilot')
        self.pending={'n':n,'pilot':None,'next':31}
    def decide(self,w,p):
        job=self.pending
        if job is None or w!=job['next']:raise ValueError('Unexpected stage')
        c=np.array([1,job['n']],dtype=np.int64)
        if w==91:keep=False
        else:
            p=np.asarray(p)
            if p.ndim!=1 or not 0<len(p)<=c[1] or not np.all((p>=0)&(p<=1)):raise ValueError('Invalid probabilities')
            real=value(p)
            if w==31:job['pilot']=real
            ref=self.cfg['ref'][w]
            rank=float(np.searchsorted(ref,real,side='right'))/len(ref)
            hist=np.asarray(self.history)
            if len(hist) and self.profile!='NoHistory':
                # Estimate how common a high-risk field is in this specimen.
                # Do not compare subsequent checkpoints to future videos.
                r0=(1.+np.sum(hist<=job['pilot']))/(1.+len(hist))
                shrink=len(hist)/(24.+len(hist))
                rank=(1.-shrink)*rank+shrink*r0
            cut=self.cuts[(w-31)//15]
            keep=bool(rank>cut and np.all(self.bank+((61-w)//15-1)*c>=0))
        if not keep:
            self.bank+=((61-w)//15)*c
            if (self.bank<0).any():raise RuntimeError('Budget overdrawn')
            self.history.append(job['pilot']);self.pending=None
        else:job['next']=w+15
        return keep
    def abort(self):
        # Charge the maximum authorized block even for an interrupted recording.
        if self.pending is not None:
            w=self.pending['next']
            self.bank+=((61-w)//15)*np.array([1,self.pending['n']])
            self.pending=None
def play(videos,read,cfg,profile='Base',order=None):
    v,first=np.unique(videos,return_index=True)
    sequence=v[np.argsort(first)] if order is None else order
    assert len(sequence)==len(v) and set(sequence)==set(v)
    L=np.zeros(len(videos),int);session=Serial(cfg,profile);events=[]
    for name in sequence:
        idx=np.flatnonzero(videos==name)
        session.start(len(idx))
        for w in W:
            if session.decide(w,read(w,idx) if w<91 else None):continue
            L[idx]=w;events.append([name,len(idx),w,*session.bank]);break
    assert np.all(L>0) and int(L.sum())<=61*len(L)
    return L,events
def calibrate(x,labels,video_ids):
    a=features(x,video_ids)
    b=np.zeros(a.shape[1]);z=a[:,1]
    reg=np.diag([300.,300.,300.,300.,300.])
    for _ in range(30):
        p=expit(z+a@b)
        d=np.linalg.solve((a.T*(p*(1-p)))@a+reg,a.T@(p-labels)+reg@b)
        b-=d
        if np.max(abs(d))<1e-8:break
    return b
def features(x,video_ids):
    z=logit(np.clip(x,1e-7,1.-1e-7))
    _,v=np.unique(video_ids,return_inverse=True)
    count=np.bincount(v)[v]-1
    others=(np.bincount(v,weights=x)[v]-x+.75)/(count+5.)
    ctx=logit(np.clip(others,1e-6,1-1.e-6))-logit(.15)
    return np.column_stack([np.ones(len(x)),z,ctx,np.tanh(.5*ctx),ctx*np.tanh(.5*z)])
def adjust(x,video_ids,b):
    a=features(x,video_ids)
    return expit(a[:,1]+a@b)
