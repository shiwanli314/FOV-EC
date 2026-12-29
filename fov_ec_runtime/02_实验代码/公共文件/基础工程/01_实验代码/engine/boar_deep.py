"""CPU inference with prefix-only convolutions. V4 companion file and policy4.py required."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from boar_v4 import canonical,observe,transform,Mixture,WINDOWS as W

HERE=Path(__file__).resolve().parent
def read_prefix(xy,w):
    if w not in W:raise ValueError("Unsupported prefix length")
    a=np.asanyarray(xy)
    if a.ndim!=3 or not len(a) or a.shape[1]<w or a.shape[2]!=2:
        raise ValueError("Need [N,T,2] coordinates and T >= requested prefix")
    p=np.asarray(a[:,:w],dtype=float)
    if not np.isfinite(p).all():raise ValueError("Nonfinite prefix")
    return p

MODELS=('D5Dual','D5Forward','D5Side','D5Fused','D5Abs','D5Shuffle','D5Mirror','D5Long','D5Residual','D5Neutral','D5Censor','D5Open')
P=12
C=8
SCALES=(3,7,15)
def motion(p):
    """Return 12 ordered 15-point patches on each of two disjoint channels.

    Local axes are defined by centered 5/9-coordinate averages. Endpoint
    stencils shrink within the prefix. No extrapolated or held-out sample
    enters any signal.
    """
    if not len(p) or p.shape[1] not in W or p.shape[2]!=2 or not np.isfinite(p).all():
        raise ValueError('Need a finite supported prefix')
    canon=canonical(np.ascontiguousarray(p,dtype=float))
    z=canon[...,0]+1j*canon[...,1]
    m=z.shape[1]
    j=np.arange(m)
    cs=np.pad(z.cumsum(1),((0,0),(1,0)))
    lo=np.maximum(j-1,0);hi=np.minimum(m-1,j+1)
    v=(z[:,hi]-z[:,lo])/(hi-lo)
    front=[];side=[]
    for half in (2,4):
        a=np.maximum(0,j-half);b=np.minimum(m,j+half+1)
        curve=(cs[:,b]-cs[:,a])/(b-a)
        tangent=(curve[:,hi]-curve[:,lo])/(hi-lo)
        speed=abs(tangent)
        valid=speed>1.e-6
        axis=tangent/np.maximum(speed,1.e-6)
        turn=axis[:,1:]*axis[:,:-1].conj()
        angle=np.where(valid[:,1:]&valid[:,:-1],np.arctan2(turn.imag,turn.real),0.)
        angle=np.pad(angle,((0,0),(1,0)))
        radial=abs(curve-curve[:,:1])
        growth=(radial[:,hi]-radial[:,lo])/(hi-lo)
        projected=v*axis.conj()
        normal=((z-curve)*axis.conj()).imag
        ds=np.where(valid[:,1:]&valid[:,:-1],np.diff(normal,axis=1),0.)
        ds=np.pad(ds,((0,0),(1,0)))
        front.extend([(speed-.55)/.45,angle/1.25,growth/.64,projected.real/.94])
        side.extend([normal/1.35,ds/1.15,projected.imag/.84,abs(normal)/1.35])
    starts=np.rint(np.linspace(0,m-15,P)).astype(int)
    ix=starts[:,None]+np.arange(15)
    a,b=(np.clip(np.stack(t,axis=-1),-5,5).astype('f') for t in (front,side))
    return np.stack([a[:,ix],b[:,ix]],axis=2)

def observe5(p):
    x,b,_=observe(p)
    return x,b,motion(p)

class Temporal(nn.Module):
    """Separate 3/7/15-point convolutions, implemented by one grouped GEMM.
    Each scale has eight filters and exactly k*d trainable coefficients per
    filter. Center-padding weights fuses the three scales into one contraction.
    """
    def __init__(self,model):
        super().__init__()
        self.model=model
        self.groups=1 if model=='D5Fused' else 2
        self.d=C*2//self.groups
        # Equal total number of filter coefficients in single vs dual models.
        self.weights=nn.ParameterList([nn.Parameter(
            torch.empty(self.groups,8,k,self.d).uniform_(-1/np.sqrt(self.d*k),1/np.sqrt(self.d*k)))
            for k in SCALES])
        # Fixed permutation only for the sequence-order control, after patch extraction.
        self.register_buffer('perm',torch.tensor(np.random.default_rng(5303).permutation(P*15)),persistent=False)

    def forward(self,wave):
        n=wave.shape[0]
        if self.model in ('D5Abs','D5Forward','D5Side','D5Shuffle'):
            a,b=wave.unbind(2)
            if self.model=='D5Forward':b=b*0.
            if self.model=='D5Side':a=a*0.
            if self.model=='D5Abs':
                # Remove signs from displacement and projected speed. Discard
                # signed derivatives and recompute from absolute displacement.
                k=b.abs().reshape(n,P,15,2,4)
                change=F.pad(torch.diff(k[...,0],dim=2),(0,0,1,0))
                b=torch.cat((k[...,:1],change.unsqueeze(-1)*(1.35/1.15),k[...,2:]),dim=-1).reshape(n,P,15,C)
            if self.model=='D5Shuffle':b=b.flatten(1,2).index_select(1,self.perm).reshape(n,P,15,C)
            wave=torch.stack((a,b),dim=2)
        if self.groups==1:
            a=wave.permute(0,1,3,2,4).reshape(1,n*P,15*self.d)
        else:
            a=wave.reshape(n*P,2,15*C).transpose(0,1)
        banks=[F.pad(t,(0,0,(15-k)//2,(15-k)//2)) for t,k in zip(self.weights,SCALES)]
        k=torch.cat(banks,dim=1).flatten(2)
        h=torch.bmm(a,k.transpose(1,2)).transpose(0,1).reshape(n,P,-1)
        return F.silu(h)
class Readout(nn.Module):
    """Three temporal statistics in each stream, then stream-specific projection."""
    def __init__(self,groups):
        super().__init__()
        self.groups=groups
        self.weight=nn.Parameter(torch.empty(groups,72,24//groups).uniform_(-.12,.12))
        self.bias=nn.Parameter(torch.zeros(24))
        self.dropout=nn.Dropout(.16)
    def forward(self,z):
        a=z.reshape(len(z),3,self.groups,24).transpose(1,2).reshape(len(z),self.groups,72)
        y=torch.bmm(a.transpose(0,1),self.weight).transpose(0,1).reshape(len(z),24)
        return self.dropout(F.silu(y+self.bias))

class Dual(Mixture):
    def __init__(self,d,model='D5Dual'):
        if model not in MODELS:raise ValueError('Unknown network')
        super().__init__(d,True,model)
        self.wavenet=Temporal(model)
        self.gate=Readout(self.wavenet.groups)
        if model in ('D5Residual','D5Neutral'):
            self.gate=WeakResidual()

class WeakResidual(Readout):
    """Use the first two values of each private stream as readouts before fusion."""
    def __init__(self):
        super().__init__(2)
        # Preserve the stream RNG budget and align sample draws with L4Mix.
        self.dropout=nn.Identity()
        self.summary=None
    def forward(self,z):
        a=z.reshape(len(z),3,2,24).transpose(1,2).reshape(len(z),2,72)
        y=torch.bmm(a.transpose(0,1),self.weight).transpose(0,1).reshape(len(z),24)+self.bias
        return .30*F.silu(y)

@lru_cache(maxsize=12)
def _load(path,model,mtime,size):
    with np.load(path,allow_pickle=False) as bank,torch.random.fork_rng(devices=[]):
        a=tuple(bank[k] for k in ('mapping','alpha','mu','sd'))
        n=len(bank['seeds']);m=len(bank['snaps'])
        if n*m!=9:raise ValueError("Unexpected seed or snapshot count")
        weights={k:torch.from_numpy(bank[k]) for k in Dual(len(a[2]),model).state_dict()}
        nets=[]
        for j in range(n*m):
            net=Dual(len(a[2]),model)
            net.load_state_dict({k:v[j] for k,v in weights.items()})
            nets.append(net.eval().requires_grad_(False))
    return a,tuple(nets),n,m

def clear_cache():
    """Release cached CPU checkpoints, e.g. before switching studies."""
    _load.cache_clear()

@torch.inference_mode()
def predict_features(i,design,model='D5Dual',by_seed=False,folder=HERE/'states',cache=True):
    """design is the uncalibrated tuple returned by observe5 for one prefix."""
    if model not in MODELS or i not in range(5):raise ValueError("Unknown model or fold")
    path=(Path(folder)/f'{model}_{i}.npz').resolve()
    stat=path.stat()
    loader=_load if cache else _load.__wrapped__
    (mapping,alpha,mu,sd),nets,n,m=loader(path,model,stat.st_mtime_ns,stat.st_size)
    x,b,s=design
    x,b=transform(x,b,mapping,alpha)
    x=np.clip((x-mu)/sd,-5,5)
    inp=tuple(torch.as_tensor(v,dtype=torch.float32,device='cpu') for v in (x,b,s))
    z=np.stack([net(*inp)[0].numpy().astype(float) for net in nets])
    q=z.reshape(n,m,len(x)).mean(1)
    return q if by_seed else q.mean(0)

def predict(i,xy,model='D5Dual',w=None,by_seed=False,folder=HERE/'states',cache=True):
    """Return logits for one supported prefix, with no suffix feature access."""
    if w is None:w=xy.shape[1]
    return predict_features(i,observe5(read_prefix(xy,w)),model,by_seed,folder,cache)
