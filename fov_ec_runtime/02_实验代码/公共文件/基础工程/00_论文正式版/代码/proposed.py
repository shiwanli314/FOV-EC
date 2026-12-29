"""One paper model. Predict at a voluntary stop or read the observed endpoint after loss."""
import sys,os
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
PAPER=Path(__file__).resolve().parents[1]
PROJECT=PAPER.parent
SOURCE=PROJECT/'16_进阶优化'
RESULTS=PAPER/'结果'
sys.path[:0]=[str(SOURCE),str(SOURCE/'调度')]
import numpy as np
from scipy.special import expit
from endpoint16 import End16,ConditionalEnd,feature_batch,buffer_size
from policy16 import choose16
from live import Refined
from enhanced.delayed import field
from joint15 import Expert15
from locked15 import W,BOARS,odds,signals,revise,OPT,changes
POLICY='reverse_bias'

class Proposed(Refined):
    """One sequential state per held animal. Only returned scores determine decisions."""
    def __init__(self,fold):
        super().__init__(fold)
        self.joint=Expert15(fold)
        self.conditional=ConditionalEnd(fold)
        self.calibrator=End16(fold)
    def reset(self):
        self.session=choose16(POLICY,self.fold)
    def acquire(self,read):
        first=read()
        if not first:raise ValueError('No registered trajectory')
        ids=list(first);packet=first
        n=len(ids);active=np.arange(n);used=31*n
        xy=np.full((n,W[-1],2),np.nan)
        stop=np.zeros(n,int);lost=np.zeros(n,bool)
        initial=np.empty(n);previous=np.empty(n);visible=np.empty((n,4))
        self.session.start(n);position=0
        for w in W:
            while position<w:
                if position:packet=read() or {}
                hit=np.array([ids[i] in packet for i in active],bool)
                lost[active[~hit]]=True
                active=active[hit]
                if not len(active):break
                xy[active,position]=np.array([packet[ids[i]] for i in active])
                position+=1
            if not len(active):
                self.session.finish();break
            stop[active]=w
            if w!=31:previous[active]=visible[active,1]
            visible[active]=self.base.prefix(xy[active,:w])
            if w==31:initial[active]=previous[active]=visible[active,1]
            active=active[self.session.select(w,visible[active,1])]
            if not len(active):break
            used+=15*len(active)
        assert not self.session.open and used==stop.sum()+15*lost.sum()
        if (stop<31).any():raise ValueError('All admissions require 31 positions')
        received=xy.copy()
        seen=buffer_size(received)
        assert (seen[~lost]==stop[~lost]).all()
        assert ((seen[lost]>=stop[lost])&(seen[lost]<stop[lost]+15)).all()
        xy[np.arange(W[-1])[None,:]>=stop[:,None]]=np.nan
        return dict(ids=np.asarray(ids),stop=stop,lost=lost,field=w,reserved=used,frames=position,
                    received=received,seen=seen,xy=xy,visible=visible,initial=initial,previous=previous)
    def score(self,rec):
        st=rec['stop'];h=rec['lost'];xy=rec['xy']
        raw=rec['visible'][:,1]
        groups=np.zeros(len(st),int)
        assert np.isnan(xy[np.arange(W[-1])[None,:]>=st[:,None]]).all()
        adjusted=field.terminal(raw,st,groups,self.base.time.ctx)
        p=self.extra.adjust(xy,st,adjusted)
        aux,long=self.estimate(xy,st)
        a,b,_,t=aux.T
        cut=odds(self.cut)
        # Corrections at the last purchased checkpoint for tracks released while still active.
        mixed=t*long+(1-t)*b
        z=odds(expit(odds(p)+.5*(mixed-p)))
        voluntary=expit(z-(.75-.5*t)*(1.-a)*np.tanh(abs(z-cut))*(st<91))
        obs=dict(p=p,st=st,lost=h,cut=self.cut)
        peer=changes(voluntary,obs,aux,raw,groups)
        sig=signals(obs,aux,raw,groups,rec['initial'],rec['previous'])
        y=revise(peer,obs,sig,OPT)
        joint=self.joint.predict(xy,st)
        gap=joint[:,0]-p
        risk=1.-np.sqrt(np.clip(joint[:,4]*t,0,1))
        s=odds(y)
        z=s+.5*risk**2*gap/(1.+(s-cut)**2)
        scores=expit(z+.75*np.tanh(abs(z-cut))*risk*gap)
        # Confirmed loss is the only route to a partially received last window.
        # This head replaces the voluntary estimate and does not consult any other exit rule.
        conditional=np.full(len(st),np.nan);endpoint=conditional.copy()
        if h.any():
            n=rec['seen'][h]
            f=feature_batch(rec['received'][h],n)
            conditional[h]=self.conditional.score(f,n,1)
            endpoint[h]=self.calibrator.infer(f,n)
            scores[h]=.5*(conditional[h]+endpoint[h])
        assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
        return dict(scores=scores,classes=scores>=self.cut,cut=self.cut,
                    conditional=conditional,endpoint=endpoint,context=adjusted,residual=p)
    def process(self,read):
        rec=self.acquire(read)
        result=self.score(rec)
        return dict(**result,**{k:rec[k] for k in ('ids','stop','seen','lost','field','reserved','frames')})
