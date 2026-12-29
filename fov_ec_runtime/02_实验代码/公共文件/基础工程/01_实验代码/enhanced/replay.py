"""Paired replays. Each checkpoint score depends only on its completed prefix."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .predictor import Predictor, POLICY, MAIN, FINAL, BOARS, W, controller

POLICIES = ('context61', 'Soft', POLICY)
REPS = (-1, -2, *range(24))


def metrics(y, p, cut, video):
    positives = p >= cut
    tp = int((positives & y).sum())
    fp = int((positives & ~y).sum())
    fn = int((~positives & y).sum())
    _, vid = np.unique(video, return_inverse=True)
    err = np.bincount(vid, weights=positives.astype(float) - y)
    return dict(N=len(y), Positive=int(y.sum()), AP=average_precision_score(y, p),
                F1=2*tp / (2*tp+fp+fn), FP=fp, FN=fn, Brier=np.mean((p-y)**2),
                Fields=len(err), Error=100*np.sum(np.abs(err)/np.bincount(vid)))


class Fold:
    def __init__(self, i, coordinates, rows):
        self.model = Predictor(i)
        self.xy = coordinates
        self.rows = rows.reset_index(drop=True)
        self.video = self.rows.ID2.to_numpy()
        self.groups = list(self.rows.groupby('ID2', sort=False).indices.items())
        self.n = len(rows)
        self.available = np.isfinite(self.xy[:, :, 0])
        assert self.available[:, :31].all()
        # Speed up repeated order tests with a cache computed from the raw coordinates.
        # The decision function only receives the current checkpoint pilot.
        self.features = np.full((5, self.n, 4), np.nan)
        self.risk = np.full((5, self.n), np.nan)
        self.corr = np.full((4, self.n), np.nan)
        for t, w in enumerate(W):
            k = np.flatnonzero(self.available[:, w-1])
            x = self.xy[k, :w]
            self.features[t, k] = self.model.prefix(x)
            if t < 4:
                self.risk[t, k] = controller.quick(controller.motion(x), self.model.pilot['models'][w])
            else:
                self.risk[t, k] = 0.

    def acquire(self, policy, rep):
        order = np.arange(len(self.groups))
        if rep == -2:
            order = order[::-1]
        if rep >= 0:
            order = np.random.default_rng(4097+rep).permutation(order)
        session = self.model.start(policy).session
        stop = np.zeros(self.n, dtype=int)
        lost = np.zeros(self.n, dtype=bool)
        ledger = []
        capsum = charged = n = 0
        for pos, j in enumerate(order):
            video, group = self.groups[j]
            idx = group
            n += len(group)
            spent = 31*len(group)
            if session is not None:
                session.start(len(group))
            for t, w in enumerate(W):
                reached = self.available[idx, w-1]
                lost[idx[~reached]] = True
                idx = idx[reached]
                if not len(idx):
                    if session is not None:
                        session.finish()
                    break
                stop[idx] = w
                if session is None:
                    if w == 61:
                        break
                else:
                    idx = idx[session.select(w, self.risk[t, idx])]
                    if not len(idx):
                        break
                spent += 15*len(idx)
            capsum += w
            charged += spent
            assert capsum <= 61*(pos+1) and charged <= 61*n
            if session is not None:
                assert not session.open
                assert 15*session.bank[0] == 61*(pos+1)-capsum
                assert 15*session.bank[1] == 61*n-charged
            assert spent == stop[group].sum()+15*lost[group].sum()
            ledger.append(dict(video=video, position=pos, n=len(group), cap=w, charged=spent,
                               used=int(stop[group].sum()), lost=int(lost[group].sum())))
        assert (stop >= 31).all() and not lost[self.rows.main].any()
        assert (stop <= self.rows.length.to_numpy()).all()
        return stop, lost, ledger

    def classify(self, stop, lost):
        t = (stop-31)//15
        idx = np.flatnonzero(lost)
        # The interruption expert is evaluated on demand, never to decide a stop.
        need = idx[~np.isfinite(self.corr[t[idx], idx])]
        if len(need):
            mask = np.zeros(self.n, dtype=bool)
            mask[need] = True
            self.corr[t[need], need] = self.model.residual.expert_logits(self.xy, mask, stop)
        logits = self.corr[t[idx], idx]
        return self.model.terminal(self.features[t, np.arange(self.n)], stop, lost,
                                   self.video, logits)


def aggregate_orders(folds):
    keys = ['rep', 'policy', 'predictor', 'cohort']
    a = folds.groupby(keys, sort=False)
    assert (a.size() == 5).all()
    df = a.agg(AP=('AP', 'mean'), F1=('F1', 'mean'), FP=('FP', 'sum'), FN=('FN', 'sum'),
               Lost=('Lost', 'sum'), N=('N','sum'), Positive=('Positive','sum'),
               cost=('cost','sum'), reserved=('reserved','sum'), scores=('scores','sum'),
               Fields=('Fields','sum'), Error=('Error','sum')).reset_index()
    df['Field'] = df.cost / 275
    df['Reserved'] = df.reserved / 20121
    df['Scored'] = df.scores / df.N
    df['MAE'] = df.Error / df.Fields
    return df.drop(columns=['cost','reserved','scores','Error'])


def replay(xy, df, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert tuple(sorted(df.ID1.unique())) == BOARS
    pred, rows, ledgers = [], [], []
    for i, name in enumerate(BOARS):
        sub = df[df.ID1 == name]
        f = Fold(i, xy[sub.index], sub)
        y = sub.y.to_numpy()
        for policy in POLICIES:
            for rep in ([-1] if policy == 'context61' else REPS):
                stop, lost, ledger = f.acquire(policy, rep)
                scores = f.classify(stop, lost)
                ledgers.extend(dict(policy=policy, rep=rep, boar=name, **d) for d in ledger)
                for model, result in scores.items():
                    if rep == -1:
                        pred.append(sub.assign(policy=policy, predictor=model, stop=stop,
                                               lost=lost, **result))
                    for cohort, col in [('main','none'), ('valid',FINAL)]:
                        sel = sub[cohort].to_numpy()
                        stats = metrics(y[sel], result[col][sel], result['cut'], f.video[sel])
                        rows.append(dict(policy=policy, rep=rep, predictor=model, cohort=cohort,
                                         boar=name, cost=sum(r['cap'] for r in ledger),
                                         reserved=sum(r['charged'] for r in ledger),
                                         scores=stop[sel].sum(), Lost=lost[sel].sum(), **stats))
        print('Order replay:', name, flush=True)
    p = pd.concat(pred, ignore_index=True).sort_values(['policy','predictor','row'])
    folds = pd.DataFrame(rows)
    orders = aggregate_orders(folds)
    assert len(p) == 20121*6 and len(orders) == 53*4
    for key, obj in [('predictions.csv.gz', p), ('order_folds.csv',folds),
                     ('orders.csv',orders), ('ledger.csv.gz',pd.DataFrame(ledgers))]:
        obj.to_csv(out/key, index=False, encoding='utf-8-sig')
    print(orders[(orders.rep == -1) & (orders.predictor == MAIN)].round(6).to_string(index=False))

