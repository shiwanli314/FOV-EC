"""Terminal scoring incorporating an estimated conditional remaining duration."""
from candidate import *
def score(obs,scale,forecast,config):
    # columns: short prediction, conditional prediction, dropout risk, survival through 119
    a,b,h,t=forecast.T
    blend,mode,g,style=config
    term=obs['p'];lost=obs['lost']
    if mode=='fixed':v=obs['mixture']
    elif mode=='long':v=obs['long']
    elif mode=='adaptive':v=b
    elif mode=='combined':v=(b+obs['long'])/2
    elif mode=='survival':v=t*obs['long']+(1-t)*b
    elif mode=='null':v=term
    else:raise ValueError(mode)
    initial=adjust(dict(obs,mixture=v),scale,blend=blend,full=0.,mix=.5)
    if not g:return initial
    s=odds(initial)
    if style=='risk':weight=.5
    elif style=='adaptive':weight=np.where(lost,.5,1.-t)
    elif style=='smooth':weight=np.where(lost,.5,.75-.5*t)
    elif style=='distance':weight=np.where(lost,.5,h*1.5)
    elif style=='only':weight=np.where(lost,.5,0.)
    elif style=='both':weight=np.where(lost,.5,.5*(1.-t))
    else:raise ValueError(style)
    out=expit(s-g*weight*(1.-a)*np.tanh(abs(s-odds(obs['cut'])))*(obs['st']<91))
    # Threshold decisions are invariant to the ranking guard.
    if g*np.max(weight)<=1:assert np.array_equal(initial>=obs['cut'],out>=obs['cut'])
    return out
def trials():
    for mode in ('adaptive','survival','combined','long','fixed'):
        for guard in ('risk','smooth','adaptive','both','off'):
            yield (.5,mode,0. if guard=='off' else 1.,guard)
def load_duration(r):
    from frozen import CACHE
    with np.load(CACHE/'duration.npz') as f:
        np.testing.assert_array_equal(f['row'],r.row)
        return f['score']