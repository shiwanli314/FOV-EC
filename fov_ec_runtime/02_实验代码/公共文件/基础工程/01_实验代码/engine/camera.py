"""Online stopping of one video at a time. Tracking IDs come from the caller.
No inspection of frame count, suffix or future clips. Main network runs after capture.
"""
from pathlib import Path
import time
import numpy as np
from scipy.special import expit
import controller,field
HERE=Path(__file__).resolve().parent
class Capture:
    """One new instance per specimen. A session can process any number of clips."""
    def __init__(self,pilot,strategy='Soft'):
        self.pilot=pilot;self.strategy=strategy
        if strategy in field.OPTIONS:self.session=field.Field(pilot,strategy)
        elif strategy in ('fixed61','fixed91'):self.session=None
        elif strategy in controller.PROFILES:self.session=controller.Serial(pilot,strategy)
        else:raise ValueError('Unknown policy')
    def acquire(self,read):
        """read() -> dict{consistent ID:(x,y)} or None at end. Reset tracker per new video.
        Include only IDs continuously visible through point 31. Lost IDs are retired.
        An interrupted block is charged in full, but its uncompleted prefix is not scored.
        """
        clock=time.perf_counter
        started=clock()
        nread=0;gates=[];ids=None;ready=False
        active=[];lost=[];charged=0;observed=0
        if self.session and getattr(self.session,'pending',None) is not None:raise ValueError('Previous capture unfinished')
        try:
            for w in controller.W:
                while nread<w:
                    packet=read()
                    if packet is None:
                        if ready:lost.extend(active)
                        break
                    nread+=1
                    if ids is None:
                        ids=list(packet)
                        X=np.full((len(ids),91,2),np.nan);length=np.zeros(len(ids),int)
                        active=list(range(len(ids)))
                    left=[i for i in active if ids[i] in packet]
                    if len(left)<len(active) and ready:lost.extend([i for i in active if ids[i] not in packet])
                    active=left
                    if not active:break
                    coords=np.asarray([packet[ids[i]] for i in active],dtype=np.float64)
                    if coords.shape!=(len(active),2) or not np.isfinite(coords).all():raise ValueError('Each tracked point must have two finite coordinates')
                    X[active,nread-1]=coords
                    if ready:observed+=len(active)
                if nread<w or not active:break
                length[active]=w
                if not ready:
                    ready=True
                    enrolled=active.copy();charged=observed=31*len(active)
                    if self.session:self.session.start(len(active))
                before=clock()
                if self.session is None:
                    if w==int(self.strategy[5:]):break
                else:
                    p=controller.quick(controller.motion(X[active,:w]),self.pilot['models'][w]) if w<91 else np.zeros(len(active))
                    if isinstance(self.session,field.Field):
                        chosen=self.session.select(w,p)
                        active=[active[i] for i in chosen]
                    elif not self.session.decide(w,p):active=[]
                    gates.append((w,(clock()-before)*1000.))
                if not active:break
                charged+=15*len(active)
        finally:
            if isinstance(self.session,field.Field) and self.session.open:self.session.finish()
            if isinstance(self.session,controller.Serial) and self.session.pending is not None:self.session.abort()
        base=dict(frames=nread,gates=gates,charged=charged,observed=observed,acquire_ms=1000.*(clock()-started))
        if not ready:return dict(base,ids=[],lost=[],lengths=np.zeros(0,int),xy=np.empty((0,91,2)))
        # Only checkpoint-complete observations leave the acquisition module.
        z=X[enrolled];L=length[enrolled]
        z[np.arange(91)[None,:]>=L[:,None]]=np.nan
        assert L.sum()<=observed<=charged and max(L)<=nread
        return dict(base,ids=[ids[i] for i in enrolled],lost=[ids[i] for i in lost],lengths=L,xy=z)

class Predictor:
    def __init__(self,name='LatentTree',fold=None,folder=HERE/'field_weights'):
        if fold not in range(5):raise ValueError('Expected a held-out fold in 0..4')
        self.name=name;self.fold=fold;self.folder=Path(folder)
        path=self.folder/f'{name}_{fold}.npz'
        with np.load(path,allow_pickle=False) as f:
            self.cut=float(f['cut']);self.terms=f['terms'].tolist()
            self.head={w:f[f'head{w}'] for w in controller.W}
            self.ctx={w:f[f'ctx{w}'] for w in controller.W}
        self.pilot=controller.load_pilot(self.folder/f'pilot_{fold}.npz')
    def start(self,policy='Soft'):return Capture(self.pilot,policy)
    def inputs(self,p):
        import boar_v4 as v4,boar_deep as net
        p=np.ascontiguousarray(p,dtype=np.float64)
        if p.ndim!=3 or p.shape[1] not in controller.W or p.shape[2]!=2 or not np.isfinite(p).all():raise ValueError('Bad input prefix')
        design=net.observe5(p)
        cols=[]
        for k in self.terms:
            if k=='NaturalHGB':a=v4.forest(p,self.fold)
            elif k in ('L4Mix','L4Mirror'):a=v4.latent(design,self.fold,k)
            else:a=net.predict_features(self.fold,design,model=k,folder=self.folder/'states')
            cols.append(a)
        return np.column_stack(cols)
    def score(self,record,context=True,correction='none'):
        """Classify after closing the camera. All terminal contexts use visible data only."""
        L=record['lengths'];x=record['xy']
        if not len(L):return dict(scores=np.empty(0),classes=np.empty(0,bool),details=np.empty((0,len(self.terms)+2+int(correction!="none"))))
        if not np.isin(L,controller.W).all():raise ValueError('Invalid terminal length')
        z=np.empty((len(L),len(self.terms)+2));z[:,-1]=0.
        for w in np.unique(L):
            sel=L==w;beta=self.head[w]
            z[sel,:-2]=self.inputs(x[sel,:w])*beta[:-1];z[sel,-2]=beta[-1]
        s=z.sum(1);raw=expit(s)
        if context:
            A=controller.features(raw,np.zeros(len(L),int))
            z[:,-1]=A[:,1]-s+np.sum(A*np.stack([self.ctx[w] for w in L]),axis=1)
        if correction not in ('none','poolLost','pilotCombo','dualPrior'):raise ValueError('Unknown lost-track option')
        if correction!='none':
            # Only trigger when a requested trajectory was actually interrupted.
            # Never use the final total duration, nor partial coordinates after the last checkpoint.
            q0=expit(z.sum(1))
            delta=np.zeros(len(q0))
            interrupted=np.isin(record['ids'],record['lost'])
            expert=None
            if interrupted.any() and correction in ('pilotCombo','dualPrior'):
                specialist='D5Censor' if correction=='pilotCombo' else 'D5Open'
                model=Predictor(specialist,self.fold,self.folder)
                expert=controller.logit(model.score(record,context=context)['scores'].clip(1.e-7,1.-1.e-7))
            with np.load(self.folder/f'shift_{self.fold}.npz') as d:
                for w in np.unique(L[interrupted]):
                    k=(L==w)&interrupted
                    mu,sd,b=(d[f'{w}_lost_{j}'] for j in range(3))
                    feat=controller.motion(x[k,:w])
                    estimate=np.clip((feat-mu)/sd,-5,5)@b[1:]+b[0]
                    anchor=controller.logit(q0[k].clip(1.e-7,1.-1.e-7))
                    pred=.5*(anchor+estimate)
                    if expert is not None:
                        proxy=2.*controller.logit(expit(pred).clip(1.e-7,1.-1.e-7))-anchor
                        pred=.5*(proxy+expert[k])
                        if correction=='dualPrior':pred=.5*(anchor+pred)
                    delta[k]=pred-z[k].sum(1)
            z=np.column_stack([z,delta])
        q=expit(z.sum(1))
        return dict(scores=q,classes=q>=self.cut,details=z)
    def process(self,session,read,correction="none"):
        rec=session.acquire(read)
        return dict(rec,**self.score(rec,context=not session.strategy.startswith('fixed'),correction=correction))
def track_callback(xy,ids=None):
    """For synchronized replay only. NaN indicates loss. No new arrivals after t=0."""
    ids=np.arange(len(xy)) if ids is None else ids
    def packets():
        for col in range(xy.shape[1]):
            yield {k:xy[i,col] for i,k in enumerate(ids) if np.isfinite(xy[i,col]).all()}
    it=packets()
    return lambda:next(it,None)

