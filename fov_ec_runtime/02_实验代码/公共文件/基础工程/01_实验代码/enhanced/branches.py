"""Cross-fitted branch controls at exactly the supplied full-admission stop points.

The 20,121 terminal scores supply same-field context. Only the 6,054 complete
trajectories enter fusion training, threshold estimation and this evaluation.
All upstream score banks consist of held-out logits. No endpoint is a feature.
"""
from pathlib import Path
import io
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ENGINE = CODE / 'engine'
BANK = HERE / 'weights' / 'branch_scores.npz'
W = (31, 46, 61, 76, 91)
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
import controller
import field

# L = three-component model; S = matched one-component control.
# H = tree; T = temporal; D/F = dual and fused kinematic networks.
CONFIGS = {
    'Full': 'LHT',
    # Retain both the historical two-head coefficients and matched variants
    # fitted under the same fusion objective as the three-head model.
    'WithoutTemporal': 'LH',
    'WithoutTemporalRefit': 'LH',
    'WithoutTree': 'LT',
    'WithoutL4Mix': 'HT',
    'TemporalOnly': 'T',
    'L4MixOnly': 'L',
    'NaturalHGBOnly': 'H',
    'SingleComponent': 'SHT',
    'D5DualTree_Temporal': 'DHT',
    'D5FusedTree_Temporal': 'FHT',
    'D5DualTree': 'DH',
    'D5FusedTree': 'FH',
}
TERMS = dict(L='L4Mix', S='L4Static', H='NaturalHGB', T='Temporal',
             D='D5Dual', F='D5Fused')


def _read(z, member):
    return np.load(io.BytesIO(z.read('Boar_LOBO_Study/' + member)), allow_pickle=False)


def _validate_bank(bank, keys):
    main = bank['main']
    folds = bank['g'][main]
    assert len(main) == 20121 and main.sum() == 6054
    assert np.all(np.diff(bank['row']) > 0)
    for key in keys:
        x = bank['train_' + key]
        t = bank['term_' + key]
        assert x.shape == (5, 5, 6054) and t.shape == (5, 20121)
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x[folds, :, np.arange(len(folds))].T,
                                   t[:, main], atol=5e-5, rtol=2e-5)


def _load_bank():
    with np.load(BANK, allow_pickle=False) as f:
        bank = dict(f)
    with ZipFile(CODE / 'cache/offline.zip') as z, ZipFile(CODE / 'cache/order.zip') as t:
        with _read(z, 'common.npz') as d:
            np.testing.assert_array_equal(d['row'], bank['row'][bank['main']])
        for key, path in (('L', 'v4/latent'), ('H', 'v3/core')):
            name = TERMS[key]
            bank['train_' + key] = np.stack(
                [_read(z, f'{path}/{name}_{w}.npy')[:5] for w in W], axis=1)
            bank['term_' + key] = np.stack(
                [_read(t, f'v5/results/enrollment/{name}_{w}.npy') for w in W])
    _validate_bank(bank, TERMS)
    return bank


def _fit(x, y):
    def objective(theta):
        score = x @ theta[:-1] + theta[-1]
        err = expit(score) - y
        loss = np.sum(np.logaddexp(0., score) - score * y)
        loss += 4. * (theta[:-1] @ theta[:-1]) + .025 * theta[-1] ** 2
        grad = np.r_[x.T @ err + 8. * theta[:-1], err.sum() + .05 * theta[-1]]
        return loss, grad
    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True,
                      method='L-BFGS-B', bounds=[(0, None)] * x.shape[1] + [(None, None)],
                      tol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def _predict(bank, stops, variant, keys):
    main, group, y, video = (bank[k] for k in ('main', 'g', 'y', 'video'))
    pred, cutoff = np.zeros(len(group)), np.zeros(len(group))
    for i in range(5):
        training = group[main] != i
        labels = y[main][training].astype(bool)
        held = group == i
        raw, cal = np.zeros(len(group)), {}
        legacy = None
        if variant == 'WithoutTemporal':
            with np.load(ENGINE / f'LatentTree_{i}.npz') as d:
                legacy = np.stack([d[f'head{w}'] for w in W])
        if variant in ('D5DualTree', 'D5FusedTree'):
            legacy = bank[f'legacy_{variant}_{i}']
        for j, w in enumerate(W):
            train_x = np.stack([bank['train_' + k][i, j, training] for k in keys], axis=1)
            beta = _fit(train_x, labels) if legacy is None else legacy[j]
            train_p = expit(train_x @ beta[:-1] + beta[-1])
            cal[w] = controller.calibrate(train_p, labels.astype(float), video[main][training])
            if w == 61:
                cutoff[held] = np.quantile(train_p[labels], .1)
            # Only read terminal logits at the requested check point.
            pick = held & (stops == w)
            terminal = np.stack([bank['term_' + k][j, pick] for k in keys], axis=1)
            assert np.isfinite(terminal).all()
            raw[pick] = expit(terminal @ beta[:-1] + beta[-1])
        pred[held] = field.terminal(raw[held], stops[held], video[held], cal)
    return pred, cutoff


def run_branches(stops, out):
    """Use all admissions for context and score the common 119-point cohort."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    stops = np.asarray(stops)
    bank = _load_bank()
    if stops.shape != (20121,) or not np.isin(stops, W).all() or (stops > bank['count']).any():
        raise ValueError('Expected 20,121 reached check points, in original enrollment order')
    main = bank['main']
    y = bank['y'].astype(bool)
    results, folds = [], []
    scores = pd.DataFrame(dict(row=bank['row'][main], video=bank['video'][main],
                               boar=bank['animals'][bank['g'][main]], stop=stops[main], y=y[main]))
    with threadpool_limits(1):
        for variant, keys in CONFIGS.items():
            probabilities, cut = _predict(bank, stops, variant, keys)
            pred = probabilities >= cut
            scores[variant] = probabilities[main]
            scores[variant + '_cut'] = cut[main]
            temp = []
            for i, animal in enumerate(bank['animals']):
                take = main & (bank['g'] == i)
                truth, p, cls = y[take], probabilities[take], pred[take]
                tp, fp, fn = (truth & cls).sum(), (~truth & cls).sum(), (truth & ~cls).sum()
                temp.append(dict(model=variant, animal=animal, n=take.sum(), positive=truth.sum(),
                                 AP=average_precision_score(truth, p), F1=2*tp/(2*tp+fp+fn),
                                 FP=fp, FN=fn, cut=cut[take][0]))
            folds.extend(temp)
            dy = pd.DataFrame(temp)
            results.append(dict(model=variant, components='+'.join(TERMS[k] for k in keys),
                                n=dy.n.sum(), positive=dy.positive.sum(), AP=dy.AP.mean(),
                                F1=dy.F1.mean(), FP=dy.FP.sum(), FN=dy.FN.sum()))
    table = pd.DataFrame(results)
    table.to_csv(out/'branches.csv', index=False, float_format='%.10g')
    pd.DataFrame(folds).to_csv(out/'branches_by_boar.csv', index=False, float_format='%.10g')
    scores.to_csv(out/'branches_scores.csv.gz', index=False)
    return table
