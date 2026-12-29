"""Reproduce the Delayed + Extra endpoints and observation costs from coordinates.

Potential prefix features are computed once per animal. The sequential controller
receives only scores of active tracks that reached the checkpoint it purchased.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .delayed import DelayedExtra, Select, verify_delayed_weights
from .predictor import BOARS, W, dual_prior, field
from .replay import REPS, aggregate_orders, metrics

POLICY = 'Delayed'
PREDICTOR = 'Extra'


def _prefixes(model, xy):
    """Compute the base scores on each finite prefix, without any labels."""
    n = len(xy)
    features = np.full((len(W), n, 4), np.nan)
    expert = np.full((len(W) - 1, n), np.nan)
    for j, w in enumerate(W):
        idx = np.flatnonzero(np.isfinite(xy[:, w - 1, 0]))
        for k in np.array_split(idx, 1 + len(idx) // 240):
            if not len(k):
                continue
            x = xy[k, :w]
            features[j, k] = model.base.prefix(x)
            # The interruption logit is looked up only after a failed extension.
            if w != W[-1]:
                expert[j, k] = model.base.residual.expert_logits(
                    x, np.ones(len(k), bool), np.full(len(k), w))
    assert np.isfinite(features[0]).all()
    return features, expert


def _acquire(groups, prefix, reference, rep):
    """Start with empty ledgers for every order and animal."""
    session = Select(reference, POLICY)
    order = np.arange(len(groups))
    if rep == -2:
        order = order[::-1]
    elif rep >= 0:
        order = np.random.default_rng(4097 + rep).permutation(order)
    stop = np.zeros(prefix.shape[1], dtype=np.int16)
    lost = np.zeros(len(stop), bool)
    ledger = []
    total_fields = total_tracks = enrolled = 0
    for position, index in enumerate(order):
        video, group = groups[index]
        active = group
        enrolled += len(group)
        paid = 31 * len(group)
        session.start(len(group))
        for j, w in enumerate(W):
            p = prefix[j, active]
            visible = np.isfinite(p)
            lost[active[~visible]] = True
            active = active[visible]
            if not len(active):
                session.finish()
                break
            stop[active] = w
            active = active[session.select(w, p[visible])]
            if not len(active):
                break
            paid += 15 * len(active)
        total_fields += w
        total_tracks += paid
        used = int(stop[group].sum())
        interrupted = int(lost[group].sum())
        assert not session.open and paid == used + 15 * interrupted
        assert 61 * (position + 1) - total_fields == 15 * session.bank[0] >= 0
        assert 61 * enrolled - total_tracks == 15 * session.bank[1] >= 0
        ledger.append(dict(video=video, position=position, n=len(group), cap=w,
                           charged=paid, used=used, lost=interrupted))
    assert enrolled == len(stop) and np.isin(stop, W).all()
    return stop, lost, ledger


def _classify(model, xy, video, features, expert, stop, lost, memo):
    t = np.searchsorted(W, stop)
    obs = features[t, np.arange(len(t))]
    assert np.isfinite(obs).all() and not (lost & (stop == W[-1])).any()
    base = model.base
    raw = obs[:, 1]
    before = field.terminal(raw, stop, video, base.time.ctx)

    # A changed field context can change the residual even at an unchanged
    # checkpoint. Reuse only identical (row, checkpoint, calibrated score) keys.
    keys = list(zip(range(len(stop)), stop, before))
    need = np.array([i for i, key in enumerate(keys) if key not in memo], dtype=int)
    if len(need):
        x = xy[need].copy()
        x[np.arange(x.shape[1])[None, :] >= stop[need, None]] = np.nan
        adjusted = model.extra.adjust(x, stop[need], before[need])
        for i, p in zip(need, adjusted, strict=True):
            memo[keys[i]] = p
    none = np.array([memo[key] for key in keys])
    opened = field.terminal(obs[:, 2], stop, video, base.specialist.ctx)
    dual = dual_prior(none, opened, obs[:, 3], lost)
    logits = expert[t[lost], np.flatnonzero(lost)]
    final = base.residual.combine(logits, lost, dual, base.cut)
    np.testing.assert_array_equal(final[~lost], none[~lost])
    assert np.isfinite(final).all()
    return dict(raw=raw, none=none, dualPrior=dual, lin_refit=final, cut=base.cut,
                before_extra=before)


def replay(xy, df, out):
    """Write original-order scores, 26 paired orders and per-video ledgers."""
    verify_delayed_weights()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assert len(xy) == len(df) == 20121 and df.row.is_unique
    assert df.row.is_monotonic_increasing and tuple(sorted(df.ID1.unique())) == BOARS
    assert df.main.sum() == 6054 and df.valid.sum() == 19991
    shape = (len(REPS), len(df))
    paired = dict(row=df.row.to_numpy(), rep=np.asarray(REPS),
                  stop=np.zeros(shape, np.int16), lost=np.zeros(shape, bool),
                  scores=np.full(shape, np.nan), cut=np.full(len(df), np.nan))
    predictions, folds, ledgers = [], [], []
    for i, animal in enumerate(BOARS):
        ix = np.flatnonzero(df.ID1.to_numpy() == animal)
        sub = df.iloc[ix].reset_index(drop=True)
        coords = xy[ix]
        model = DelayedExtra(i)
        features, expert = _prefixes(model, coords)
        video = sub.ID2.to_numpy()
        groups = list(sub.groupby('ID2', sort=False).indices.items())
        y = sub.y.to_numpy(bool)
        paired['cut'][ix] = model.base.cut
        memo = {}
        for j, rep in enumerate(REPS):
            stop, lost, ledger = _acquire(groups, features[:, :, 1], model.ref, rep)
            assert not lost[sub.main.to_numpy()].any()
            assert (stop <= sub.length.to_numpy()).all()
            result = _classify(model, coords, video, features, expert, stop, lost, memo)
            paired['stop'][j, ix] = stop
            paired['lost'][j, ix] = lost
            paired['scores'][j, ix] = result['lin_refit']
            if rep == -1:
                predictions.append(sub.assign(policy=POLICY, predictor=PREDICTOR,
                                              stop=stop, lost=lost, **result))
            ledgers.extend(dict(policy=POLICY, rep=rep, boar=animal, **r) for r in ledger)
            for cohort, col in [('main', 'none'), ('valid', 'lin_refit')]:
                use = sub[cohort].to_numpy(bool)
                stats = metrics(y[use], result[col][use], result['cut'], video[use])
                folds.append(dict(policy=POLICY, rep=rep, predictor=PREDICTOR,
                                  cohort=cohort, boar=animal,
                                  cost=sum(r['cap'] for r in ledger),
                                  reserved=sum(r['charged'] for r in ledger),
                                  scores=stop[use].sum(), Lost=lost[use].sum(), **stats))
        print('Delayed + Extra replay:', animal, flush=True)

    p = pd.concat(predictions, ignore_index=True).sort_values('row')
    folds = pd.DataFrame(folds)
    orders = aggregate_orders(folds)
    assert (len(p), len(folds), len(orders), len(ledgers)) == (20121, 260, 52, 7150)
    np.testing.assert_array_equal(p.row, paired['row'])
    np.testing.assert_array_equal(p.lin_refit, paired['scores'][0])
    assert np.isfinite(paired['scores']).all() and np.isfinite(paired['cut']).all()
    for name, data in [('predictions.csv.gz', p), ('order_folds.csv', folds),
                       ('orders.csv', orders), ('ledger.csv.gz', pd.DataFrame(ledgers))]:
        data.to_csv(out / name, index=False, encoding='utf-8-sig')
    np.savez_compressed(out / 'paired.npz', **paired)
    print(orders[orders.rep == -1].round(6).to_string(index=False), flush=True)
