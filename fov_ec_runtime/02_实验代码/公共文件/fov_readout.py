"""FOV-EC readout. The observation policy retains its original coefficients."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

WEIGHTS = {31: 1.08, 46: 1.08, 61: 2.33, 76: 1.24, 91: 1.24}
PARAMS = (0.14, 0.20, 0.50, 1.25, 0.09, 0.80, 1.25, 0.60)


def _fit(x, y, positive_weight):
    sw = np.where(y, positive_weight, 1.0)
    sw /= sw.mean()
    a, b = np.full(x.shape[1], 16.), .025

    def objective(theta):
        score = x @ theta[:-1] + theta[-1]
        error = (expit(score) - y) * sw
        loss = np.sum(sw * (np.logaddexp(0., score) - score * y))
        loss += a @ (theta[:-1] ** 2) + b * theta[-1] ** 2
        grad = np.r_[x.T @ error + 2. * a * theta[:-1], error.sum() + 2. * b * theta[-1]]
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method='L-BFGS-B',
                      bounds=[(0, None)] * x.shape[1] + [(None, None)], tol=1.e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def fit_head(bank, fold, keys='LHT'):
    """Fit the readout on complete training tracks in one outer split."""
    from enhanced import branches
    main = bank['main']
    train = bank['g'][main] != fold
    y = bank['y'][main][train].astype(bool)
    videos = bank['video'][main][train]
    coefs, ctx = {}, {}
    for j, (w, weight) in enumerate(WEIGHTS.items()):
        x = np.stack([bank['train_' + k][fold, j, train] for k in keys], axis=1)
        beta = _fit(x, y, weight)
        coefs[w] = beta
        p = expit(x @ beta[:-1] + beta[-1])
        ctx[w] = branches.controller.calibrate(p, y.astype(float), videos)
        if w == 61:
            cut = float(np.quantile(p[y], .10))
    return coefs, ctx, cut


def _logit(s, eps=1.e-9):
    x = s.clip(eps, 1. - eps)
    return np.log(x) - np.log1p(-x)


def revise(s, w, r, m, e, l, params=PARAMS):
    _, _, down, up, gate, lcap, hcap, _ = params
    z = _logit(s)
    lo = np.clip(_logit(r[:, -1]) - z, -lcap, 0.) * (w < 61)
    near = np.minimum.reduce([r[:, 1], m[:, 2], e[:, 2]])
    hi = np.clip(_logit(near) - z, 0., hcap) * (l[:, 0] > gate)
    weak = np.where(lo == 0, s, expit(z + .30 * lo))
    strong = np.where((lo == 0) & (hi == 0), s, expit(z + down * lo + up * hi))
    return weak, strong


def adjust(base, risk, near, blind, cap=PARAMS[-1]):
    a, b, r = near.astype(float), blind.astype(float), risk.astype(float)
    effect = (_logit((r[:, 1:4] * a).sum(1), 1.e-5)
              - _logit((r[:, 1:4] * b).sum(1), 1.e-5))
    mask = (a[:, 0] > b[:, 0]) & (r[:, 3] > r[:, 1]) & (effect < 0)
    out = base.copy()
    out[mask] = expit(_logit(base[mask], 1.e-5) + effect[mask].clip(-cap, 0.))
    return out


def score_observations(model, o, life, exit_p, params=PARAMS):
    s = model.predict(o, *params[:2]).copy()
    ix = np.flatnonzero(~(o['lost'] | o['extend']))
    w = o['st'][ix]
    a, b = [p[(w - 31) // 15, ix] for p in life]
    r = o['risk19'][ix]
    s[ix] = adjust(s[ix], r, a, b, params[-1])
    s[ix] = revise(s[ix], w, r, o['neural'][ix], o['extra'][ix], a, params)[1]
    h = o['lost'] & (o['seen'] >= 61) & (o['seen'] < 91)
    s[h] = exit_p[h]
    return s
