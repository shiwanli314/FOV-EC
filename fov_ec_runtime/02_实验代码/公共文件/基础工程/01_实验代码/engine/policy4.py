"""Sequential AP-regret screening and prefix-score calibration.
Training takes aligned OOF probabilities from the outer TRAINING animals.
Inference takes a callback for currently active rows, never a future matrix.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

WINDOWS = (31, 46, 61, 76, 91)


def _odds(x):
    return logit(np.clip(x, 1e-7, 1.-1e-7))


def _one_regret(x, teacher, kind):
    """Loss of expected unnormalised AP or AUC when one score is moved.

    Every other item keeps the 91-point teacher's ordering. Conditional on
    these probabilities, outcomes are *modelled* as independent Bernoulli.
    AP numerator = sum_i y_i * sum_{j<=i} y_j/i, ranks 1,...,n. Swapping
    q with an adjacent t at ranks k,k+1 costs |q-t|(1+sum_before)/k/(k+1).
    The random AP denominator is replaced by the same sum of teacher mass
    for either ordering, with the numerator used in subsequent fitting.
    """
    order = np.argsort(-teacher, kind='stable')
    q = teacher[order]
    m = len(q)
    r = np.arange(m)
    # Position after removing that item's own occurrence from the list.
    s = np.searchsorted(-q, -x[order], side='left') - (q > x[order])
    before = np.r_[0., q.cumsum()[:-1]]
    def interval(z, lo, hi):
        pre = np.r_[0., z.cumsum()]
        return pre[hi] - pre[lo]
    if kind == 'auc':
        # Divide by expected negatives so this has the units of AP numerator.
        cost = np.where(s<r, interval(q,s,r)-q*(r-s),
                           q*(s-r)-interval(q,r+1,s+1)) / max(1., m-q.sum())
    elif kind == 'ap':
        up = (1.+before)/((r+1.)*(r+2.))
        # On the way down the moving item was in the reference prefix.
        weight = 1./np.maximum(1., r*(r+1.))
        down = (1.+before)*weight
        lo,hi = r+1,s+1
        cost = np.where(s<r, interval(q*up,s,r)-q*interval(up,s,r),
                   q*interval(down,lo,hi)-interval(down*q,lo,hi)
                   -q*q*interval(weight,lo,hi)+q*interval(weight*q,lo,hi))
    else:
        raise ValueError(kind)
    result = np.zeros(m)
    result[order] = np.maximum(cost, 0.)
    return result


def _target(x, teacher, groups, kind):
    cost = np.zeros(len(x))
    for g in np.unique(groups):
        ix = groups == g
        cost[ix] = _one_regret(x[ix], teacher[ix], kind)
    return cost

# Fixed exploratory profiles. Each risk ratio is a tolerance in units of
# expected positive mass, not the fraction of trajectories retained.
PROFILES = {
    # w31 risk, w46 risk, relative weight on AUC regret, fraction of 61-point
    # leeway to spend on the 76-point inspection, weight on distilled p91.
    'Rank':      (.010, .006, .5, .4, .10),
    'RankAP':    (.010, .006,  0., .4, .10),
    'RankEarly': (.016, .003, .5, .4, .10),
    'RankTight': (.006, .004, .5, .4, .10),
    'RankLate':  (.006, .010, .5, .4, .10),
    'RankSplit': (.010, .006, .5, 1., .10),
    'RankDeep':  (.010, .006, .5, 0., .10),
    'RankAUC':   (.014, .008, 2., .4, .10),
    'RankMix':   (.016, .012, .5, .4, .40),
}
MODES = ('raw','ridge','trend','bend')


def _regress(X, target, penalty, offset=0., family='binomial'):
    """Damped Newton solver with a zero-centred Gaussian penalty."""
    a = np.zeros(X.shape[1])
    I = np.diag(np.broadcast_to(penalty, a.shape))
    if family=='poisson':
        a[0] = np.log(np.maximum(1e-8, target.mean()))
    for _ in range(60):
        z = offset+X@a
        mu = expit(z) if family=='binomial' else np.exp(np.clip(z,-30.,10.))
        var = mu*(1.-mu) if family=='binomial' else mu
        d = np.linalg.solve((X.T*var)@X+I, X.T@(mu-target)+I@a)
        a -= d / max(1., np.max(np.abs(d))/1.5)
        if np.max(np.abs(d)) < 1.e-8:
            break
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite GLM coefficients")
    return a


def _design(logits, mode):
    z=logits[-1]
    prev=logits[-2] if len(logits)>1 else z
    mean=np.mean(logits[:-1],axis=0) if len(logits)>1 else z
    c=[np.ones_like(z), z]
    if mode in ('anchor','pair'):
        return np.column_stack([z-logits[0]])
    if mode=='slope':
        return np.column_stack([z-u for u in logits[:-1] or [z]])
    if mode=='ridge':
        c.extend(logits[:-1])
    if mode in ('trend','bend','risk'):
        c.extend((prev-z, mean-z))
    if mode in ('bend','risk'):
        # Saturating asymmetry and size of changes in evidence.
        c.extend((abs(prev-z), abs(mean-z), np.tanh(z/2.)*(mean-z),
                  np.tanh(z/2.)*abs(mean-z)))
    if mode=='risk':
        c.extend((np.logaddexp(z,0.), np.logaddexp(z+3.,0.)))
    return np.column_stack(c)


def _setup(inside, groups, labels):
    groups, labels=np.asarray(groups),np.asarray(labels,float)
    if groups.ndim!=1 or not len(groups) or groups.shape!=labels.shape:
        raise ValueError("Need aligned group and outcome vectors")
    if not np.array_equal(np.unique(labels), [0.,1.]):
        raise ValueError("Need both classes in the training data")
    P={w:np.asarray(inside[w],float) for w in WINDOWS}
    if any(v.shape!=labels.shape or not np.all((0<=v)&(v<=1)) for v in P.values()):
        raise ValueError("Invalid inner probabilities")
    return P,groups,labels


def _train(inside,groups,labels, modes=MODES):
    P,groups,labels=_setup(inside,groups,labels)
    cfg={'base':{},'predict':{mode:{} for mode in modes},'cut':float(np.quantile(P[61][labels>0],.10))}
    history=[]
    for w in WINDOWS:
        z=_odds(P[w])
        history.append(z)
        for mode in modes:
            if mode=='raw': continue
            X=_design(history,mode)
            if mode in ('anchor','slope','pair'):
                if mode=='pair':
                    cfg['predict'][mode][w]=_pairfit(X,z,labels,groups)
                else:
                    cfg['predict'][mode][w]=_regress(X,labels,200.,z)
                continue
            reg=np.full(X.shape[1], {'ridge':150., 'trend':300.,'bend':500.}[mode])
            reg[0]=reg[1]=300.
            cfg['predict'][mode][w]=_regress(X,labels,reg,z)
        if w==91: break
        X=_design(history,'risk')
        reg=np.full(X.shape[1],8.)
        reg[:2]=[1.e-5,.5]
        base=cfg['base'][w]={}
        for kind in ('ap','auc'):
            cost=_target(P[w],P[91],groups,kind)
            # log link yields positive risk even for scores near zero.
            base[kind]=_regress(X,cost,reg,family='poisson')
        base['p91']=_regress(X[:,:2],P[91],[1.e-5,3.])
    return cfg


def _profile(trained, strategy, mode):
    if strategy not in PROFILES or mode not in MODES:
        raise ValueError((strategy,mode))
    return dict(strategy=strategy, mode=mode, base=trained['base'],cut=trained['cut'],
                predict=trained['predict'][mode])


def fit(inside,groups,labels,strategy='PathFlat',mode='ridge'):
    """Fit on outer-training animals' inner OOF scores only."""
    if strategy in LOADS:
        return _load_config(_train(inside,groups,labels,(mode,)),inside,strategy,mode)
    if strategy in SELECTORS:
        return dict(_selection(inside,groups,labels,mode),strategy=strategy)
    trained=_train(inside,groups,labels,(mode,))
    if strategy in PATHS:
        return _path_config(trained,_paths(inside,trained),strategy,mode)
    return _profile(trained,strategy,mode)


def _priority(history, base, profile):
    X=_design(history,'risk')
    mass=expit(X[:,:2]@base['p91'])
    ap=np.exp(np.clip(X@base['ap'],-30.,1.))
    auc=np.exp(np.clip(X@base['auc'],-30.,1.))
    return ap+profile[2]*auc+profile[4]*mass,mass


def _score(p,history,w,mode,predict):
    if mode=='raw':
        return p
    return expit(history[-1]+_design(history,mode)@predict[w])


def replay(n, read, config):
    """Read scores only for still-active rows. Return (length, score)."""
    if n<1 or int(n)!=n:
        raise ValueError("Need a nonempty batch")
    if config['strategy'] in LOADS:
        return _load_replay(n,read,config)
    if config['strategy'] in SELECTORS:
        return _selected_replay(n,read,config)
    if config['strategy'] in PATHS:
        return _plan(n,read,config)
    profile=PROFILES[config['strategy']]
    score=np.zeros(n)
    length=np.zeros(n,dtype=np.int16)
    active=np.arange(n)
    remaining=2*n
    history=[]
    for j,w in enumerate(WINDOWS):
        if not len(active):
            break
        p=np.asarray(read(w,active),float)
        if p.shape!=active.shape or not np.all((0<=p)&(p<=1)):
            raise ValueError(f"Invalid active scores for {w}")
        history.append(_odds(p))
        length[active]=w
        score[active]=_score(p,history,w,config['mode'],config['predict'])
        if not remaining: break
        priority,mass=_priority(history,config['base'][w],profile)
        order=np.argsort(priority,kind='stable')
        # k continuations consume k units now and at most (4-j)*k
        # units through 91. This interval keeps the exact budget feasible.
        lo=(remaining+3-j)//(4-j)
        hi=min(len(active),remaining)
        if j<=1:
            budget=profile[j]*mass.sum()
            drop=np.searchsorted(np.cumsum(priority[order]),budget,side='right')
            k=int(np.clip(len(active)-drop,lo,hi))
        else:
            k=lo+round(profile[3]*(hi-lo))
        assert 0<=lo<=k<=hi
        keep=order[len(active)-k:]
        active=active[keep]
        history=[v[keep] for v in history]
        remaining-=k
    assert remaining==0 and int(length.sum())==61*n
    return length, score

# Receding-horizon path matching. Each value specifies the AUC and
# probability components, step-cost exponent and actual risk function.
PATHS={
    'PathRank':   (.5, .10, 1., 'rank'),
    'PathValue':  (.5, .10, 0., 'rank'),
    'PathMid':    (.5, .10, .5, 'rank'),
    'PathEarly':  (.5, .10, 2., 'rank'),
    'PathGuard':  (.5, .50, 1., 'rank'),
    'PathAP':     (0., .10, 1., 'rank'),
    'PathRisk':   (1., 0., 1., 'rank'),
    'PathMass':   (0., 1., 1., 'mass'),
    'PathOdds':   (0., 1., 1., 'raw'),
    'PathFlat':   (0., 1., 0., 'mass'),
    'PathHalf':   (0., 1., .5, 'mass'),
    'PathCost':   (0., 1., 2., 'mass'),
}


def _risks(history,base):
    X=_design(history,'risk')
    return np.vstack((
        np.exp(np.clip(X@base['ap'],-30.,1.)),
        np.exp(np.clip(X@base['auc'],-30.,1.)),
        expit(X[:,:2]@base['p91']),
        expit(history[-1])
    ))


def _paths(inside,cfg):
    """Library of OOF *predicted* continuation values, without labels."""
    hist=[]; db=[]
    for w in WINDOWS[:-1]:
        hist.append(_odds(np.asarray(inside[w],float)))
        db.append(_risks(hist,cfg['base'][w]))
    return np.stack(db)


def _price(risks, window, pars):
    # Threshold on value per unit of time saved by stopping here.
    auc,mass,exponent,mode=pars
    if mode=='rank':
        value=risks[0]+auc*risks[1]+mass*risks[2]
    elif mode=='mass':
        value=risks[2]
    else:
        value=risks[3]
    return value/((4-window)**exponent)


def _path_config(cfg,db,strategy,mode):
    pars=PATHS[strategy]
    prices=np.vstack([_price(r,j,pars) for j,r in enumerate(db)])
    out=dict(strategy=strategy,mode=mode,base=cfg['base'],predict=cfg['predict'][mode],cut=cfg['cut'])
    out['library']=[]
    for j in range(3):
        idx=np.argsort(db[j,3],kind='stable')
        cross=np.minimum.accumulate(prices[j+1:,idx],axis=0)
        out['library'].append((db[j,3,idx],cross))
    return out


def _match(prior, p, remaining, window, config):
    """Project future prefix prices onto each visible score.

    For a shadow price z, a future increment is granted iff every price up
    to that increment exceeds z. Thus the projected count above z equals
    the number of pathwise running minima exceeding z. Interpolate using
    the neighbouring empirical paths, reset forecast on each actual read.
    """
    lo=(remaining+3-window)//(4-window)
    hi=min(len(prior),remaining)
    if lo==hi:
        return lo
    ref,cross=config['library'][window]
    h=32
    rank=np.searchsorted(ref,p,side='left')
    start=np.clip(rank-h//2,0,max(0,len(ref)-h))
    # Cumulative number of predicted future purchases at each price.
    # Instead of materialising n*h trajectories solve by monotone bisection.
    low,high=0.,float(prior.max())+1.e-12
    stop=start+min(len(ref),h)
    for _ in range(23):
        z=.5*(low+high)
        count=np.r_[0,(cross>z).sum(axis=0).cumsum()]
        expected=1.+(count[stop]-count[start])/(stop-start)
        if np.sum(expected[prior>z])>remaining: low=z
        else: high=z
    return int(np.clip(np.count_nonzero(prior>high),lo,hi))


def _plan(n,read,config):
    pars=config['params'] if 'params' in config else PATHS[config['strategy']]
    active=np.arange(n)
    history=[]
    remaining=2*n
    length=np.zeros(n,dtype=np.int16)
    score=np.zeros(n)
    for j,w in enumerate(WINDOWS):
        if not len(active): break
        p=np.asarray(read(w,active),float)
        if p.shape!=active.shape or not np.all((0<=p)&(p<=1)):
            raise ValueError(f"Invalid active scores for {w}")
        history.append(_odds(p))
        length[active]=w
        score[active]=_score(p,history,w,config['mode'],config['predict'])
        if remaining==0: break
        unit_price=_price(_risks(history,config['base'][w]),j,pars)
        k=_match(unit_price,p,remaining,j,config)
        order=np.argsort(-unit_price,kind='stable')[:k]
        active=active[order]
        history=[v[order] for v in history]
        remaining-=k
    assert remaining==0 and int(length.sum())==61*n
    return length, score


# Policy-level leave-one-training-animal-out selection. The upstream OOF
# scores remain fixed, as in v3. The outer test fold is never part of them.
SELECTION=('PathRank','PathAP','PathEarly','PathValue','PathMass','PathFlat',
           'PathGuard','PathCost')
SELECTORS=('InnerAP','InnerBalanced','LocalAP','LocalBalanced','LocalRobust')


def _descriptor(p):
    # Approximate inverse CDF of pilot probabilities in the unlabelled batch.
    return np.quantile(p,np.linspace(.01,.99,51))


def _loss(t,p):
    order=np.argsort(-p,kind='stable')
    s=p[order]
    last=np.flatnonzero(np.r_[s[:-1]!=s[1:],True])
    pos=t[order].cumsum()[last]
    neg=last+1-pos
    dr=np.diff(pos,prepend=0)/pos[-1]
    ap=np.sum(dr*pos/(last+1))
    auc=1.-np.sum(dr*(neg+np.r_[0,neg[:-1]]))/(2.*neg[-1])
    return [ap,auc,np.mean((t-p)**2)]


def _select(config,p):
    scores=config['inner_scores']
    selector=config['strategy']
    if selector.startswith('Local'):
        # A smooth weight on similarity of distributions. Reference scores
        # and candidate outcomes come from the inner training animals only.
        d=np.mean(np.abs(config['pilot']-_descriptor(p)),axis=1)
        weight=np.exp(-d/.05)
    else:
        weight=np.ones(len(scores))
    value=scores[:,:,0]
    if not selector.endswith('AP'):
        value=value+scores[:,:,1]-scores[:,:,2]
    mean=np.average(value,axis=0,weights=weight)
    if selector.endswith('Robust'):
        mean-=.5*np.average(np.abs(value-value.mean(axis=1,keepdims=True)),axis=0,weights=weight)
    return SELECTION[int(np.argmax(mean))]


def _selection(inside,groups,labels,mode='ridge'):
    P,groups,labels=_setup(inside,groups,labels)
    inner=[];pilot=[]
    for h in np.unique(groups):
        tr=groups!=h
        if len(np.unique(labels[~tr]))!=2:
            continue
        innerP={w:z[tr] for w,z in P.items()}
        subset={w:z[~tr] for w,z in P.items()}
        pilot.append(_descriptor(subset[31]))
        train=_train(innerP,groups[tr],labels[tr],(mode,))
        db=_paths(innerP,train)
        row=[]
        for k in SELECTION:
            trial=_path_config(train,db,k,mode)
            _,s=_plan((~tr).sum(),lambda w,ix:subset[w][ix],trial)
            row.append(_loss(labels[~tr],s))
        inner.append(row)
    if not inner:
        raise ValueError('Inner validation requires both classes within at least one training animal')
    train=_train(P,groups,labels,(mode,))
    db=_paths(P,train)
    return dict(inner_scores=np.asarray(inner), pilot=np.asarray(pilot),
                options={k:_path_config(train,db,k,mode) for k in SELECTION},
                cut=train['cut'],mode=mode)


def _selected_replay(n,read,config):
    pilot=np.asarray(read(31,np.arange(n)),float)
    if pilot.shape!=(n,) or not np.all((0<=pilot)&(pilot<=1)):
        raise ValueError("Invalid active scores for 31")
    strategy=_select(config,pilot)
    return _plan(n,lambda w,ix:pilot[ix] if w==31 else read(w,ix),config['options'][strategy])



# Alternative restricted calibration of changes in evidence. Pairwise
# calibration operates on positive-negative pairs from the same animal.
def _pairfit(X,z,labels,groups):
    rng=np.random.default_rng(31415)
    pairs=[]
    for g in np.unique(groups):
        plus=np.flatnonzero((groups==g)&(labels==1))
        minus=np.flatnonzero((groups==g)&(labels==0))
        if not len(plus) or not len(minus): continue
        pairs.append(np.stack([rng.choice(plus,2048),rng.choice(minus,2048)]))
    a,b=np.hstack(pairs)
    return _regress(X[a]-X[b],np.ones(len(a)),200.,z[a]-z[b])


LOADS={'LoadMass':'PathMass','LoadAP':'PathAP','LoadRank':'PathRank'}


def _load_config(train,inside,strategy,mode):
    cfg=_path_config(train,_paths(inside,train),LOADS[strategy],mode)
    cfg.update(strategy=strategy,db=_paths(inside,train))
    del cfg['library']
    return cfg


def _load_replay(n,read,config):
    pilot=np.asarray(read(31,np.arange(n)),float)
    if pilot.shape!=(n,) or not np.all((0<=pilot)&(pilot<=1)):
        raise ValueError("Invalid pilot scores")
    # L=91 costs four 15-point units. At most one half of the batch can
    # reach 91. Increase the price exponent as estimated positive mass
    # approaches that limiting capacity, capped at exponent 2.
    demand=pilot.mean()
    exponent=min(2.,demand/max(.5-demand,1e-6))
    a,b,_,typ=PATHS[LOADS[config['strategy']]]
    pars=(a,b,exponent,typ)
    db=config['db']
    prices=np.vstack([_price(r,j,pars) for j,r in enumerate(db)])
    cfg=dict(config,params=pars,library=[])
    for j in range(3):
        idx=np.argsort(db[j,3],kind='stable')
        cross=np.minimum.accumulate(prices[j+1:,idx],axis=0)
        cfg['library'].append((db[j,3,idx],cross))
    return _plan(n,lambda w,ix:pilot[ix] if w==31 else read(w,ix),cfg)


def decision_cuts(inside,groups,labels,strategy='LoadMass',mode='ridge'):
    """Compute alternative decision thresholds solely within training animals.

    The supplied base probabilities are held fixed. At this policy-specific
    validation level, fit both allocation and calibration on all training
    animals except the one being scored, then pool training positive rows.
    """
    P,groups,labels=_setup(inside,groups,labels)
    scores=np.empty(len(labels))
    for animal in np.unique(groups):
        valid=groups==animal
        cfg=fit({w:p[~valid] for w,p in P.items()},groups[~valid],labels[~valid],strategy,mode)
        ids=np.flatnonzero(valid)
        _,scores[valid]=replay(len(ids),lambda w,ix:P[w][ids[ix]],cfg)
    q=float(np.quantile(P[61][labels==1],.1))
    d=float(np.quantile(scores[labels==1],.1))
    return {'q10':q,'policy_q10':d,'logit_half':float(expit(.5*(_odds(q)+_odds(d))))}
