"""Streaming inference from finite prefixes. No labels or final lengths enter a decision."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, logit

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
import camera
import field
import controller
import boar_deep
import boar_v4
from .temporal import TemporalBranch
from .interruption import Interruption

W = controller.W
POLICY = 'grid059'
RECHECK = 0.25
MAIN = 'add_tempavg'
FINAL = 'lin_refit'
WEIGHTS = ENGINE / 'field_weights'
BOARS = ('balder', 'berthrand', 'emperador', 'heimdall', 'loki')


class ReviewField(field.Field):
    """The reference is fitted on the training pigs. Recheck only an ongoing extension."""
    def __init__(self, pilot):
        super().__init__(pilot, 'Soft')
        ref = np.asarray(pilot['ref'][31])
        if not len(ref) or np.any(np.diff(ref) < 0):
            raise ValueError('Expected sorted pilot reference')
        self.review_at = ref[int(len(ref) * RECHECK)]

    def select(self, w, p):
        if self.open and w > 31 and self.target is not None and w < self.target and len(p):
            priority = controller.value(np.asarray(p)) * (len(p) / 20.) ** .5
            if priority < self.review_at:
                self.target = w
        return super().select(w, p)


def odds(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def dual_prior(core, open_prob, shift, lost):
    """Apply the original two-prior logit correction only to failed extensions."""
    result = core.copy()
    z = odds(core[lost])
    prior = 2 * odds(expit(.5 * (z + shift[lost]))) - z
    result[lost] = expit(.5 * z + .25 * (prior + odds(open_prob[lost])))
    return result


class StudyCapture(camera.Capture):
    """Track the score policy separately from the physical capture rule."""
    def __init__(self, pilot, policy):
        if policy not in (POLICY, 'Soft', 'History', 'context61', 'fixed61'):
            raise ValueError('Unknown observation policy')
        rule = {POLICY: 'Soft', 'context61': 'fixed61'}.get(policy, policy)
        super().__init__(pilot, rule)
        self.policy = policy
        if policy == POLICY:
            self.session = ReviewField(pilot)

    def acquire(self, read):
        record = super().acquire(read)
        record['policy'] = self.policy
        return record


class Predictor:
    """One held-out boar. Use a fresh start() for each observation sequence."""
    def __init__(self, fold):
        if fold not in range(len(BOARS)):
            raise ValueError('Expected a held-out fold in 0..4')
        self.fold = fold
        self.base = camera.Predictor('LatentTree', fold, WEIGHTS)
        self.specialist = camera.Predictor('D5Open', fold, WEIGHTS)
        assert self.base.terms == ['L4Mix', 'NaturalHGB']
        self.pilot = self.base.pilot
        self.time = TemporalBranch(fold)
        self.residual = Interruption(fold)
        self.cut = self.time.cut
        with np.load(WEIGHTS / f'shift_{fold}.npz', allow_pickle=False) as z:
            self.shifts = {w: tuple(z[f'{w}_lost_{i}'] for i in range(3)) for w in W[:-1]}

    def start(self, policy=POLICY):
        return StudyCapture(self.pilot, policy)

    def prefix(self, xy):
        """Raw branch results for one observed window. No future length argument."""
        xy = np.ascontiguousarray(xy, dtype=np.float64)
        if (xy.ndim != 3 or xy.shape[1] not in W or xy.shape[2] != 2
                or len(xy) == 0 or not np.isfinite(xy).all()):
            raise ValueError('A nonempty finite N x window x 2 array is required')
        w = xy.shape[1]
        view = boar_deep.observe5(xy)
        original = np.column_stack((boar_v4.latent(view, self.fold, 'L4Mix'),
                                    boar_v4.forest(xy, self.fold)))
        joined = np.column_stack((original, self.time.predict(xy)))
        comp = boar_deep.predict_features(self.fold, view, model='D5Open',
                                          folder=WEIGHTS / 'states')
        h, t, d = self.base.head[w], self.time.heads[w], self.specialist.head[w]
        shift = np.zeros(len(xy))
        if w != W[-1]:
            mu, sd, coef = self.shifts[w]
            motion = controller.motion(xy)
            shift = np.clip((motion - mu) / sd, -5, 5) @ coef[1:] + coef[0]
        return np.column_stack((expit(original @ h[:-1] + h[-1]),
                                expit(joined @ t[:-1] + t[-1]),
                                expit(comp * d[0] + d[-1]), shift))

    def terminal(self, values, lengths, lost, videos, residual_logits):
        """Calibrate within a closed field and return intermediate and final scores."""
        if not np.isfinite(values).all() or np.any(lost & (lengths == W[-1])):
            raise ValueError('Invalid terminal observations')
        open_prob = field.terminal(values[:, 2], lengths, videos, self.specialist.ctx)
        results = {}
        for pred, index, ctx, cut in [('base', 0, self.base.ctx, self.base.cut),
                                      (MAIN, 1, self.time.ctx, self.cut)]:
            raw = values[:, index]
            unadjusted = field.terminal(raw, lengths, videos, ctx)
            dual = dual_prior(unadjusted, open_prob, values[:, 3], lost)
            final = self.residual.combine(residual_logits, lost, dual, cut)
            np.testing.assert_array_equal(final[~lost], unadjusted[~lost])
            results[pred] = dict(raw=raw, none=unadjusted, dualPrior=dual,
                                 lin_refit=final, cut=cut)
        return results

    def score(self, record, predictor=MAIN, correction=None):
        if correction is None:
            correction = 'raw' if record.get('policy') == 'fixed61' else FINAL
        if predictor not in ('base', MAIN) or correction not in ('none', 'dualPrior', FINAL, 'raw'):
            raise ValueError('Unknown predictor or correction')
        lengths = record['lengths']
        lost = np.isin(record['ids'], record['lost'])
        coordinates = record['xy']
        cut = self.cut if predictor == MAIN else self.base.cut
        if not len(lengths):
            return dict(scores=np.empty(0), classes=np.empty(0, bool), cut=cut)
        visible = np.empty((len(lengths), 4))
        for w in np.unique(lengths):
            take = lengths == w
            visible[take] = self.prefix(coordinates[take, :w])
        logits = self.residual.expert_logits(coordinates, lost, lengths)
        group = np.zeros(len(lengths), dtype=int)
        scores = self.terminal(visible, lengths, lost, group, logits)[predictor][correction]
        return dict(scores=scores, classes=scores >= cut, cut=cut)

    def process(self, session, read, predictor=MAIN, correction=None):
        record = session.acquire(read)
        return dict(record, **self.score(record, predictor, correction))

