"""Fold-specific endpoint adjustment after an observed interruption."""

from pathlib import Path

import numpy as np
from scipy.special import expit, logit


_WINDOWS = (31, 46, 61, 76)
_WEIGHTS = Path(__file__).resolve().parent / 'weights'


def _logit(p):
    return logit(np.clip(p, 1.e-7, 1. - 1.e-7))


def _norm(v):
    return np.sqrt((v * v).sum(-1))


def _avg(v):
    return v.mean(1)


def _sd(v):
    return v.std(1)


def _mx(v):
    return v.max(1)


def _divide(x, y):
    return x / (y + 1.e-4)


def _smooth(x, k):
    return np.lib.stride_tricks.sliding_window_view(x, k, axis=1).mean(-1)


def _features(a):
    """Return the 122 columns of the frozen prefix feature map in training order."""
    n, w, _ = a.shape
    u = a - a[:, :1]
    p = np.diff(u, axis=1)
    t = _norm(p)
    s = _avg(t)
    r = _norm(u)
    dx, dy = p[:, :, 0], p[:, :, 1]
    acceleration = _norm(np.diff(p, axis=1))
    sm = _smooth(u, 10)
    ds = np.diff(sm[:, 2:], axis=1)
    path = _norm(ds)
    # The training proxy uses the same horizontal step in both components.
    h = 2 * _norm(dx[:, 11:, None] + ds)
    centered = sm[:, 3:] - sm[:, 3:4]
    dr = _norm(centered)
    peak = _mx(dr)
    end = dr[:, -1]
    rise = peak - end
    m = w - 12
    d = peak / m
    va, vh = _avg(path), _avg(h)
    dt = dr[:, -1] - dr[:, -6]
    extrap = (peak + np.maximum(0, 1.2 * dt - rise)) / (m + 6)
    size = np.full(n, w, dtype=float)
    columns = [
        size, 1 / (size - 12), s, _sd(t), _avg(t == 0), _avg(t == 1), _avg(t**2),
        _avg(abs(dx)), _avg(abs(dy)), _avg(dx**2), _avg(dy**2), _mx(t),
        _avg(acceleration), _sd(acceleration), _avg(_norm(u[:, 2:] - u[:, :-2])) / 2,
        _avg(_norm(u[:, 4:] - u[:, :-4])) / 4, _avg(np.sum(p[:, 1:] * p[:, :-1], axis=2)),
        d, va, vh, _sd(path), _sd(h), _mx(h), _avg(h == 0), rise, dt, end / m,
        peak / (m + 6), peak / (m + 14), extrap, _divide(end, peak), _divide(d, s),
        _divide(va, s), _divide(vh, s), _divide(extrap, s), _divide(peak / (m + 6), s),
        _divide(peak / (m + 14), s), _mx(r) / w, r[:, -1] / w,
        (m - 1 - np.argmax(dr, axis=1)) / m, _mx(dr[:, :-7]) / m, peak - _mx(dr[:, :-7]),
    ]
    for q in (t, abs(dx), abs(dy), path, h, np.diff(dr, axis=1)):
        columns.extend([_avg(q[:, -5:]), _avg(q[:, -10:]), _sd(q[:, -8:]), _avg(q[:, :8])])
    for k in (4, 7, 14):
        smooth = _smooth(u, k)
        r1 = _norm(smooth - smooth[:, :1])
        speed = _norm(np.diff(smooth, axis=1))
        columns.extend([
            _avg(speed), _sd(speed), _mx(r1) / (w - k), r1[:, -1] / (w - k),
            _mx(r1) - r1[:, -1], _mx(r1) - _mx(r1[:, :-6]), _avg(speed[:, -6:]),
        ])
    columns.extend(q / (size - 12) for q in (
        s, _sd(t), _avg(t == 0), va, vh, d, rise, dt, _sd(h), _avg(t[:, -8:]), _avg(h[:, -8:]),
    ))
    # Local extrapolations refer only to displacements within the visible prefix.
    for k in (3, 7, 12):
        velocity = (centered[:, -1] - centered[:, -1-k]) / k
        for dt in (3, 7, 12):
            extended = np.maximum(peak, _norm(centered[:, -1] + velocity * dt))
            columns.append(extended / (m + dt))
        delta = end - dr[:, -1-k]
        columns.extend([delta, rise - delta, _norm(velocity),
                        np.sum(velocity * centered[:, -1], axis=1) / (end + .01)])
    columns.extend(peak / (m + dt) for dt in (0, 7, 14))
    return np.column_stack(columns).astype(np.float32)


class Interruption:
    """Use the last completed checkpoint only when a requested extension failed."""

    def __init__(self, fold):
        if not isinstance(fold, (int, np.integer)) or fold not in range(5):
            raise ValueError('Expected a held-out fold in 0..4')
        with np.load(_WEIGHTS / f'lin_{fold}.npz', allow_pickle=False) as f:
            self.weights = dict(f)
        self.anchor = float(self.weights['anchor'])

    def _prefix_logits(self, xy):
        m = self.weights
        x = _features(xy)
        x -= m['mean']
        x /= m['scale']
        x = x.clip(-6, 6)
        u = (x @ m['coef'].T + m['intercept']) / m['resid_sd']
        indicators = np.column_stack([u, np.sort(u, axis=1),
                                      np.minimum(u, 0).sum(1), np.maximum(u, 0).sum(1)])
        vx = np.column_stack([x, indicators.clip(-6, 6)]).astype(np.float32)
        pred = []
        for coef, bias in zip(m['net_coef'], m['net_bias']):
            out = vx @ coef + bias
            inv = np.exp(.58 - 1.65 * np.tanh(out[:, 4:8]))
            passes = expit((u + out[:, :4]) * inv)
            joint = np.clip(passes.prod(1), 1.e-8, 1. - 1.e-6)
            pred.append(expit(logit(joint) + .6 * out[:, 8]))
        return _logit(np.mean(pred, axis=0))

    def expert_logits(self, xy, lost, stop):
        """One logit per interrupted row, preserving the order of the lost mask."""
        x = np.asarray(xy)
        lost = np.asarray(lost, dtype=bool)
        stop = np.asarray(stop)
        if x.ndim != 3 or x.shape[2] != 2 or lost.shape != (len(x),) or stop.shape != lost.shape:
            raise ValueError('Expected N x T x 2 coordinates and two length-N vectors')
        idx = np.flatnonzero(lost)
        lengths = stop[idx]
        if not np.isin(lengths, _WINDOWS).all() or np.any(lengths > x.shape[1]):
            raise ValueError('Interrupted rows must have a completed 31, 46, 61 or 76 point window')
        scores = np.empty(len(idx), dtype=float)
        for w in _WINDOWS:
            rows = np.flatnonzero(lengths == w)
            if len(rows):
                prefix = np.asarray(x[idx[rows], :w], dtype=np.float64)
                if not np.isfinite(prefix).all():
                    raise ValueError('Non-finite point in the completed prefix')
                scores[rows] = self._prefix_logits(prefix)
        return scores

    def combine(self, logits, lost, baseline, cut):
        """Re-use prefix logits with a predictor's own training-fold threshold."""
        lost = np.asarray(lost, dtype=bool)
        logits = np.asarray(logits, dtype=float)
        p = np.asarray(baseline, dtype=float).copy()
        if p.ndim != 1 or p.shape != lost.shape or logits.shape != (lost.sum(),):
            raise ValueError('Expected one baseline per row and one logit per interruption')
        if not np.isfinite(logits).all() or not np.all((p >= 0.) & (p <= 1.)):
            raise ValueError('Expected valid baseline probabilities and finite logits')
        if not 0. < float(cut) < 1.:
            raise ValueError('Invalid fold threshold')
        slope = np.clip(_logit(float(cut)) / _logit(self.anchor), .30, 1.25)
        risk = expit(np.where(logits < 0, logits * slope, logits))
        p[lost] = expit(.25 * _logit(p[lost]) + .75 * _logit(risk))
        return p

    def adjust(self, xy, lost, stop, baseline, cut):
        """Return corrected dualPrior scores, preserving all voluntary stops."""
        return self.combine(self.expert_logits(xy, lost, stop), lost, baseline, cut)
