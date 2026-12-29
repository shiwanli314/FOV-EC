"""Delayed field scheduling with Extra terminal correction for frozen study folds.

A sequence belongs to one animal. Every video supplies a callback yielding ID -> (x, y)
for all tracks present through point 31. Once released or lost an ID cannot rejoin.
The acquisition policy receives raw three-branch probabilities at reached windows.
"""
from pathlib import Path
from time import perf_counter_ns
import csv
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from .predictor import Predictor, W, BOARS, odds, dual_prior, field, camera

WEIGHTS = Path(__file__).resolve().parent / 'delayed_weights'
POLICY = 'Delayed'
METHOD = 'Extra'


def verify_delayed_weights():
    """Verify the five fold-specific tree banks and the training reference table."""
    hashes = json.loads((WEIGHTS/'sha256.json').read_text(encoding='utf-8'))
    if set(hashes) != {'reference.csv', *(f'ET{i}.npz' for i in range(len(BOARS)))}:
        raise ValueError('Incomplete Delayed weight manifest')
    for name, digest in hashes.items():
        with (WEIGHTS/name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Delayed weight checksum mismatch: '+name)


def get_reference(fold):
    if fold not in range(len(BOARS)):
        raise ValueError('Expected a held-out fold in 0..4')
    with (WEIGHTS/'reference.csv').open(encoding='utf-8', newline='') as stream:
        ref = {(int(r['window']), float(r['discount'])): float(r['prior'])
               for r in csv.DictReader(stream) if r['boar'] == BOARS[fold]}
    if set(ref) != {(w, 1.) for w in W[:-1]}:
        raise ValueError('Missing uncertainty reference for trained checkpoints')
    # The selected schedule uses summed uncertainty, with no field-size rescaling.
    return ref


class Select:
    """Field and track budgets each accrue two 15-point blocks per unit at 31 points."""
    def __init__(self, ref, config=POLICY):
        if config != POLICY:
            raise ValueError('Expected Delayed')
        self.ref = dict(ref)
        if not all(np.isfinite(self.ref[w, 1.]) and self.ref[w, 1.] > 0. for w in W[:-1]):
            raise ValueError('Invalid training reference')
        self.style = config
        self.bank = np.zeros(2, dtype=int)
        self.open = False
        self.cumulative = 0.
        self.videos = 0

    def start(self, n):
        if self.open or n <= 0:
            raise ValueError('Finish the preceding field and provide a nonempty new field')
        self.size = n
        self.current = self.bank + np.array([2, 2*n])
        self.open = True
        self.previous = None
        self.last = W[0]

    def finish(self):
        if not self.open or (self.current < 0).any():
            raise ValueError('Invalid field budget state')
        self.bank = self.current.copy()
        self.open = False

    def select(self, w, p):
        p = np.asarray(p)
        if (not self.open or w != self.last or p.ndim != 1 or len(p) == 0 or
                not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()):
            raise ValueError('Expected reached checkpoint probabilities')
        if w == W[-1] or self.current.min() <= 0:
            self.finish()
            return np.empty(0, dtype=int)
        uncertainty = p*(1.-p)
        rank = uncertainty.sum() / self.ref[w, 1.]
        if w == W[0]:
            # Normalize by previously seen fields only. Eight initial pseudo-fields.
            self.scale = (self.cumulative+8)/(self.videos+8)
            self.videos += 1
            self.cumulative += rank
        rank /= self.scale
        price = np.exp((2.-self.current[0])/5.)
        if self.previous is not None:
            rank = .75*rank + .25*self.previous
        self.previous = rank
        if rank < price:
            self.finish()
            return np.empty(0, dtype=int)
        blocks = min(int(self.current[0]), (W[-1]-w)//15)
        cap = min(len(p), max(1, int(self.current[1])//blocks))
        chosen = np.argsort(-uncertainty, kind='stable')[:cap]
        if w > W[0]:
            # This is a continuation filter and never a class threshold.
            chosen = chosen[p[chosen] >= .005]
        if not len(chosen):
            self.finish()
            return chosen
        self.current -= np.array([1, len(chosen)])
        self.last = w+15
        return chosen


def vectors(xy):
    """Twenty motion features and seven standardized rule margins in training order."""
    w = xy.shape[1]
    xy = xy.astype(float)
    z = xy[:, :, 0]+1j*xy[:, :, 1]
    cum = np.pad(z.cumsum(1), ((0, 0), (1, 0)))
    average = (cum[:, 10:]-cum[:, :-10])/10.
    u = average[:, 3:]-average[:, 3:4]
    radius = abs(u)
    d = np.diff(z, axis=1)
    vel = abs(d)
    # Preserve the horizontal-axis convention of the original lateral-speed proxy.
    side = 2*abs((1+1j)*d[:, 11:].real+np.diff(average[:, 2:], axis=1))
    v = (76.8*vel.mean(1)-5.35).astype('f')
    a = (1.28*side.mean(1)-.16).astype('f')
    p = (76.8*abs((z[:, 12:]-z[:, 2:-10])/10.).mean(1)).astype('f')
    rlast = radius[:, -1]
    peak = radius.max(1)
    s = peak*76.8/107
    f, fs = (119-w)/118, (119-w)/107
    k = min(15, (w-13)//2)
    old = (u[:, -1-k]-u[:, -1-2*k])/k
    late = (u[:, -1]-u[:, -1-k])/k
    turn = np.angle(late*old.conj())/k
    forward = u[:, -1]/(rlast+.1)
    fut = 119-w
    phi = .32*turn*fut
    proj = u[:, -1]+fut*late*np.exp(1j*phi)*np.sinc(phi/np.pi)
    cvel = np.abs(np.diff(u, axis=1))
    smooth = 76.8*abs((z[:, -1]-z[:, 0])/(w-1))
    lin0 = peak*76.8/(w-12)
    lin1 = np.maximum(peak, abs(u[:, -1]+late*fut))*76.8/107
    lin2 = np.maximum(peak, abs(proj))*76.8/107
    gaps = np.column_stack([(v-97)/(6+f*20), (a-3.5)/(.22+f*.8), (.32*v-lin0)/(6+fs*18),
        (.71*v-p)/(7+fs*17), (.32*v-lin1)/(5+fs*18), (.32*v-lin2)/(5+fs*18), (.32*v-s)/(2+fs*18)])
    vals = np.column_stack([v, a, p, lin0, .32*v-lin0, .71*v-p, lin1, lin2, vel.std(1),
        side.std(1), v-24*a, rlast/(peak+1), abs(late), (late*forward.conj()).real, abs(turn), smooth,
        vel[:, -12:].mean(1)-vel.mean(1), side[:, -10:].mean(1)-side.mean(1),
        cvel[:, -10:].mean(1)-cvel.mean(1), np.mean(vel==0, axis=1)])
    return vals, np.tanh(gaps)


class Residual:
    """Evaluate the exported ExtraTrees correction without loading pickled estimators."""
    def __init__(self, fold):
        if fold not in range(len(BOARS)):
            raise ValueError('Expected a held-out fold in 0..4')
        with np.load(WEIGHTS/f'ET{fold}.npz', allow_pickle=False) as bank:
            self.a = dict(bank)
        if int(self.a['fold']) != fold or len(self.a['feature']) != 48:
            raise ValueError('Invalid residual tree bank')

    def predict(self, x):
        a = self.a
        x = np.asarray(x, dtype='f')
        if x.shape != (len(x), 29) or not np.isfinite(x).all():
            raise ValueError('Expected 29 finite features for each trajectory')
        k = np.arange(len(a['feature']))[:, None]
        row = np.arange(len(x))[None, :]
        node = np.zeros((len(k), len(x)), dtype=int)
        for _ in range(10):
            col = a['feature'][k, node]
            left = x[row, col.clip(0)] <= a['threshold'][k, node]
            node = np.where(col < 0, node, np.where(left, a['children_left'][k, node],
                                                       a['children_right'][k, node]))
        if (a['feature'][k, node] >= 0).any():
            raise ValueError('Unexpected tree depth')
        return a['value'][k, node].mean(axis=0)

    def adjust(self, xy, stop, p):
        xy, stop, p = np.asarray(xy), np.asarray(stop), np.asarray(p)
        if (xy.ndim != 3 or xy.shape[2] != 2 or p.shape != (len(xy),) or
                stop.shape != p.shape or not np.isin(stop, W).all() or
                (stop > xy.shape[1]).any() or ((p < 0) | (p > 1)).any()):
            raise ValueError('Inconsistent trajectory, checkpoint or probability arrays')
        s = odds(p)
        x = np.empty((len(s), 29), dtype='f')
        for w in np.unique(stop):
            mask = stop == w
            motion, gap = vectors(xy[mask, :int(w)])
            x[mask] = np.column_stack([motion, gap, stop[mask], s[mask]])
        return expit(s+self.predict(x).clip(-1.25, 1.25))


class DelayedExtra:
    """A new instance or reset() starts a fresh sequence of fields for one fold."""
    def __init__(self, fold):
        self.base = Predictor(fold)
        self.extra = Residual(fold)
        self.cut = self.base.cut
        self.ref = get_reference(fold)
        self.reset()

    def reset(self):
        self.session = Select(self.ref, POLICY)

    def acquire(self, read):
        packet = read()
        if not packet:
            raise ValueError('A nonempty first frame is required')
        ids = list(packet)
        n = len(ids)
        active = np.arange(n)
        xy = np.full((n, W[-1], 2), np.nan)
        lost = np.zeros(n, bool)
        stop = np.zeros(n, int)
        visible = np.empty((n, 4))
        charged = W[0]*n
        self.session.start(n)
        position = 0
        for w in W:
            while position < w:
                if position:
                    packet = read() or {}
                keep = np.array([ids[i] in packet for i in active], dtype=bool)
                lost[active[~keep]] = True
                active = active[keep]
                if not len(active):
                    break
                xy[active, position] = np.array([packet[ids[i]] for i in active])
                position += 1
            if not len(active):
                self.session.finish()
                break
            stop[active] = w
            visible[active] = self.base.prefix(xy[active, :w])
            active = active[self.session.select(w, visible[active, 1])]
            if not len(active):
                break
            charged += 15*len(active)
        if (stop < W[0]).any():
            raise ValueError('All registered tracks must be visible through checkpoint 31')
        if charged != stop.sum()+15*lost.sum() or self.session.open:
            raise ValueError('Inconsistent acquisition ledger')
        xy[np.arange(W[-1])[None, :] >= stop[:, None]] = np.nan
        return dict(ids=np.asarray(ids), stop=stop, lost=lost, field=w, reserved=charged,
                    frames=position, xy=xy, visible=visible)

    def score(self, record):
        values, stop, lost, xy = (record[k] for k in ('visible', 'stop', 'lost', 'xy'))
        group = np.zeros(len(stop), dtype=int)
        p = field.terminal(values[:, 1], stop, group, self.base.time.ctx)
        q = self.extra.adjust(xy, stop, p)
        opened = field.terminal(values[:, 2], stop, group, self.base.specialist.ctx)
        dual = dual_prior(q, opened, values[:, 3], lost)
        logits = self.base.residual.expert_logits(xy, lost, stop)
        final = self.base.residual.combine(logits, lost, dual, self.cut)
        return dict(raw=values[:, 1].copy(), context=p, none=q, dualPrior=dual, lin_refit=final,
                    scores=final, cut=self.cut, classes=final >= self.cut)

    def process(self, read):
        record = self.acquire(read)
        output = self.score(record)
        return dict(output, **{k:record[k] for k in ('ids','stop','lost','field','reserved','frames')})


def run_direct(xy, df, out, repeats=1):
    """Time the raw coordinate callback path after warm-up. Keep all stages for the first pass."""
    from run import packet_source, reader
    if repeats < 1:
        raise ValueError('Positive repeats required')
    verify_delayed_weights()
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    fields, scores = [], []
    for fold, animal in enumerate(BOARS):
        m = DelayedExtra(fold)
        sub = df[df.ID1 == animal]
        videos = [(v, t.index.to_numpy(), packet_source(xy[t.index]))
                  for v, t in sub.groupby('ID2', sort=False)]
        # Warm-up outside measured times. Model parameters do not change over a session.
        m.process(reader(max(videos, key=lambda z: len(z[1]))[2]))
        for rep in range(repeats):
            m.reset()
            cost = reserved = count = 0
            for pos, (video, ix, packets) in enumerate(videos):
                read = reader(packets)
                start = perf_counter_ns()
                rec = m.acquire(read)
                middle = perf_counter_ns()
                result = m.score(rec)
                end = perf_counter_ns()
                np.testing.assert_array_equal(rec['ids'], np.arange(len(ix)))
                assert rec['frames'] <= rec['field']
                cost += rec['field']
                reserved += rec['reserved']
                count += len(ix)
                assert 61*(pos+1)-cost == 15*m.session.bank[0] >= 0
                assert 61*count-reserved == 15*m.session.bank[1] >= 0
                fields.append(dict(fold=fold, rep=rep, video=video, n=len(ix), cap=rec['field'],
                                   frames=rec['frames'], lost=rec['lost'].sum(), charged=rec['reserved'],
                                   acquire_ms=(middle-start)/1e6, score_ms=(end-middle)/1e6,
                                   total_ms=(end-start)/1e6))
                if rep == 0:
                    scores.append(df.loc[ix, ['row']].assign(
                        policy=POLICY, p=result['scores'], pred=result['classes'], stop=rec['stop'],
                        lost=rec['lost'], cut=m.cut, raw=result['raw'], context=result['context'],
                        none=result['none'], dualPrior=result['dualPrior'], lin_refit=result['lin_refit']))
            print(POLICY, METHOD, animal, 'repeat', rep+1, 'fields', len(videos),
                  'cap', cost, 'charged', reserved, flush=True)
    pd.DataFrame(fields).to_csv(out/'fields.csv', index=False)
    pd.concat(scores, ignore_index=True).sort_values('row').to_csv(out/'stream.csv.gz', index=False)


def demo():
    """Study fold 0 with synthetic positions and a forced loss in continued fields."""
    verify_delayed_weights()
    model = DelayedExtra(0)
    rng = np.random.default_rng(95)
    xy = rng.normal(size=(100, W[-1], 2)).cumsum(1)
    xy[1::3, 38:] = np.nan
    cost = charged = 0
    for j in range(5):
        result = model.process(camera.track_callback(xy))
        cost += result['field']
        charged += result['reserved']
        assert cost <= 61*(j+1) and charged <= 61*len(xy)*(j+1)
        assert np.isfinite(result['scores']).all()
        assert np.array_equal(result['classes'], result['scores'] >= model.cut)
        print(POLICY, METHOD, j+1, 'cap', result['field'], 'lost', result['lost'].sum())
