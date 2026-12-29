"""FOV-EC. One sequential reader per boar, one packet callback per field."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '公共文件'))
from 项目路径 import STUDY
sys.path.insert(0, str(STUDY))
from live21 import BOARS, POLICY, Candidate21, adjust21, bind21
from live19 import additional, field31, predicted18, updated
from endpoint16 import buffer_size
from enhanced import branches
from enhanced.predictor import boar_deep, boar_v4
from fov_readout import PARAMS, WEIGHTS, adjust, fit_head, revise
import numpy as np
from scipy.special import expit


class Proposed(Candidate21):
    """Share L/H/T logits between the frozen acquisition head and the fitted readout."""
    def __init__(self, fold):
        super().__init__(fold, POLICY)
        self.readout, self.base.time.ctx, self.cut = fit_head(branches._load_bank(), fold)
        if set(self.readout) != set(WEIGHTS) or set(WEIGHTS) != set(branches.W):
            raise ValueError('Incomplete five-window fusion head')

    def prefix(self, xy):
        """One batch, in the current active order. No lengths or unreached points."""
        xy = np.ascontiguousarray(xy, dtype=np.float64)
        if (xy.ndim != 3 or not len(xy) or xy.shape[2] != 2
                or xy.shape[1] not in branches.W or not np.isfinite(xy).all()):
            raise ValueError('Expected finite active prefixes at a regular checkpoint')
        w = xy.shape[1]
        view = boar_deep.observe5(xy)
        logits = np.column_stack((boar_v4.latent(view, self.fold, 'L4Mix'),
                                  boar_v4.forest(xy, self.fold), self.base.time.predict(xy)))
        control = self.base.time.heads[w]
        readout = self.readout[w]
        return (expit(logits @ control[:-1] + control[-1]),
                expit(logits @ readout[:-1] + readout[-1]))

    def acquire(self, read):
        """Use the control head alone for all six purchases, including the optional 106 gate."""
        packet = read()
        if not packet:
            raise ValueError('Empty field')
        ids = list(packet)
        n = len(ids)
        active = np.arange(n)
        xy = np.full((n, branches.W[-1], 2), np.nan)
        stop = np.zeros(n, int)
        lost = np.zeros(n, bool)
        initial, previous, raw, control = np.empty((4, n))
        position, reserved = 0, 31*n
        self.session.start(n)
        for w in branches.W:
            while position < w:
                if position:
                    packet = read() or {}
                hit = np.array([ids[i] in packet for i in active], bool)
                lost[active[~hit]] = True
                active = active[hit]
                if not len(active):
                    break
                xy[active, position] = [packet[ids[i]] for i in active]
                position += 1
            if not len(active):
                self.session.finish()
                break
            # The priority ordering can change after every decision.
            stop[active] = w
            if w > 31:
                previous[active] = raw[active]
            control[active], raw[active] = self.prefix(xy[active, :w])
            if w == 31:
                initial[active] = previous[active] = raw[active]
            active = active[self.session.select(w, control[active])]
            if not len(active):
                break
            reserved += 15*len(active)
        if (stop < 31).any():
            raise ValueError('All admissions require 31 positions')
        assert not self.session.open and reserved == stop.sum() + 15*lost.sum()
        received = xy.copy()
        seen = buffer_size(received)
        assert np.all(seen[~lost] == stop[~lost])
        assert np.all((stop[lost] <= seen[lost]) & (seen[lost] < stop[lost]+15))
        xy[np.arange(branches.W[-1])[None, :] >= stop[:, None]] = np.nan
        # additional() reads column 1. Switch to the readout only after it bills the last gate.
        return dict(ids=np.asarray(ids), stop=stop, lost=lost, field=w, reserved=reserved,
                    frames=position, received=received, seen=seen, xy=xy,
                    visible=np.column_stack((raw, control)), initial=initial, previous=previous)

    def process(self, read):
        with bind21():
            rec = self.acquire(read)
            out = additional(self.session, rec, read, self.policy18)
        rec['visible'] = rec['visible'][:, ::-1]
        o = self.initial_scores(rec)
        st, h, xy = o['st'], o['h'], rec['xy']
        first = xy[:, :31]
        peer = field31(first)
        neural = np.empty((len(st), 6))
        risk = np.zeros((len(st), 15))
        ordinary = ~(out['lost'] | out['extend'])
        for w in branches.W:
            hit = st == w
            if hit.any():
                neural[hit] = self.net18.predict(xy[hit, :w], peer[hit], self.end17)
            ix = hit & ordinary
            if ix.any():
                risk[ix] = self.new.model.predict(xy[ix, :w], peer[ix], self.end17)

        base = predicted18(o, neural)
        if h.any():
            base[h] = self.conv.predict(rec['received'][h], rec['seen'][h], o['v17'][h])
        o.update(extend=out['extend'], neural=neural)
        scores = updated(o, base, risk, rate=PARAMS[0], lift=PARAMS[1])

        # A sixth-window request is either complete or interrupted after point 91.
        ids, tail = out['extra'], out.pop('tail')
        failed = out['lost'][ids]
        if failed.any():
            ix = ids[failed]
            scores[ix] = self.later18.predict_lost(tail[failed], out['seen'][ix])
        if (~failed).any():
            ix = ids[~failed]
            scores[ix] = self.long.predict(tail[~failed], peer[ix])

        mid = out['lost'] & (out['seen'] >= 61) & (out['seen'] < 91)
        if mid.any():
            scores[mid] = adjust21(self.conv, rec['received'][mid], out['seen'][mid], scores[mid])
        for w in branches.W:
            ix = np.flatnonzero(ordinary & (st == w))
            if not len(ix):
                continue
            args = (xy[ix, :w], first, ix, peer[ix])
            near = self.spatial.from_prefix(*args)
            blind = self.individual.from_prefix(*args)
            corrected = adjust(scores[ix], risk[ix], near, blind)
            _, scores[ix] = revise(corrected, st[ix], risk[ix], neural[ix],
                                   o['extra'][ix].astype(float), near)
        if not (np.isfinite(scores).all() and np.all((0 <= scores) & (scores <= 1))):
            raise ValueError('Invalid readout')
        return dict(**out, ids=rec['ids'], scores=scores, sensitivity=scores,
                    cut=self.cut, classes=scores >= self.cut)


if __name__ == '__main__':
    print('FOV-EC sequential model')
    print(list(enumerate(BOARS)))
