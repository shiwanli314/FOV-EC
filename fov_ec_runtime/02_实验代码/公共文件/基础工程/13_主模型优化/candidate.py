"""Causal post-acquisition scoring. No outcomes, lengths, identifiers or future positions."""
from frozen import np
from enhanced.delayed import odds
from scipy.special import expit
def adjust(obs,scale,blend=.5,full=.5,mix=0.,guard=0.,kind='diff'):
    p=obs['p'];lost=obs['lost'];a=obs['short']
    # Uninterrupted: bounded update in log odds, without having to know the actual horizon.
    s=odds(p)+full*(obs['long']-p)+mix*(obs['mixture']-p)
    if blend:
        u=(1-blend)*obs['e']+blend*odds(a)
        v=.25*odds(obs['dual'])+.75*np.where(u<0,u*scale,u)
        s=np.where(lost,v,s)
    else:s=np.where(lost,odds(p),s)
    # Diagnostic option: attenuate disagreement away from the fixed operating cut.
    if guard:
        diff=(1-a) if kind=='risk' else expit(s)-a
        s=s-guard*diff*np.tanh(abs(s-odds(obs['cut'])))*(obs['st']<91)
    return expit(s)
def configs():
    yield 'original',None
    yield 'short_only',dict(blend=.5,full=0.)
    yield 'long_only',dict(blend=0.,full=.5)
    for w in [.5,1.]:
        for f,m in [(1.,0.),(.5,0.),(0.,.5),(.5,.5)]:
            kw=dict(blend=w,full=f,mix=m)
            tag=f'S{w:g}L{f:g}M{m:g}'
            yield tag,kw
            yield tag+'D',dict(**kw,guard=.5)
            yield tag+'R',dict(**kw,guard=.5,kind='risk')
