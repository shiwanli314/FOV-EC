"""Resource-bounded multivariate MultiROCKET-HYDRA for the paired prefix study.

MultiROCKET (Tan et al., 2022): https://doi.org/10.1007/s10618-022-00844-1
HYDRA and their combination (Dempster et al., 2023):
https://doi.org/10.1007/s10618-023-00939-3

Fit a new aeon MultiRocket and both feature scalers for each training set.
The fixed HYDRA kernels transform each prefix independently. No group or
terminal information is supplied to the feature transforms or classifier.
"""
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpotrf
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cohort import SEED


N_KERNELS = 168
N_MR = N_KERNELS * 2 * 4
N_HYDRA = 1152
BLOCK = 1024
ALPHA = 100.


def setup(key, series, work, jobs):
    """Cache deterministic per-prefix HYDRA features only, independent of splits."""
    from hydra_features import DIM, transform
    import torch
    assert key == 'mrh' and series.shape[1:] == (6, 64) and DIM == N_HYDRA
    work = Path(work)
    torch.set_num_threads(jobs)
    fixed = np.lib.format.open_memmap(work / 'mrh_hydra.npy', mode='w+',
                                      dtype=np.float32, shape=(len(series), DIM))
    for first in range(0, len(series), BLOCK):
        fixed[first:first + BLOCK] = transform(series[first:first + BLOCK])
    fixed.flush()
    print('MR-HYDRA fixed bank', fixed.shape, flush=True)
    return series, fixed, work


class _TrainingRows:
    """Pass a lazy row subset to HYDRA's blocked training scaler."""
    def __init__(self, bank, train):
        self.bank, self.train = bank, train
        self.shape = len(train), bank.shape[1]

    def __len__(self):
        return len(self.train)

    def __getitem__(self, sl):
        return self.bank[self.train[sl]]


def _slices(n):
    for first in range(0, n, BLOCK):
        yield slice(first, min(first + BLOCK, n))


def _weighted_ridge(features, target, weights, dims):
    """Blockwise double-precision normal equations with an unpenalized intercept."""
    gram = np.zeros((dims, dims), dtype=np.float64, order='F')
    gram.flat[::dims+1] = ALPHA
    gram[0, 0] = 0.
    rhs = np.zeros(dims, dtype=np.float64)
    for s in _slices(len(target)):
        roots = np.sqrt(weights[s])
        design = features(s)
        design *= roots[:, None]
        # Update only the lower triangle, in place.
        gram = dsyrk(1., design.T, beta=1., c=gram, lower=1, overwrite_c=1)
        rhs += design.T @ (target[s] * roots)
    factor, code = dpotrf(gram, lower=1, clean=0, overwrite_a=1)
    if code != 0:
        raise ArithmeticError(f'Ridge Cholesky failed at {code}')
    z = solve_triangular(factor, rhs, lower=True, check_finite=False)
    return solve_triangular(factor, z, lower=True, trans='T', check_finite=False)


def predict(key, series, x, train, test, y, w, jobs):
    """Return weighted ridge decision scores for a single held-out partition."""
    from aeon.transformations.collection.convolution_based import MultiRocket
    from hydra_features import apply_scale, fit_scale
    raw, fixed, work = series
    train, test = np.asarray(train), np.asarray(test)
    y, w = np.asarray(y, dtype=np.float64), np.asarray(w, dtype=np.float64)
    assert key == 'mrh' and x.shape == (len(raw), 40)
    assert y.shape == w.shape == train.shape and len(train) > 1
    assert np.isin(y, [0., 1.]).all() and np.isfinite(w).all() and (w > 0).all()
    assert np.intersect1d(train, test).size == 0
    desc = StandardScaler().fit(x[train], sample_weight=w)
    sparse = fit_scale(_TrainingRows(fixed, train))
    mr = MultiRocket(n_kernels=N_KERNELS, n_features_per_kernel=4, normalise=False,
                     n_jobs=jobs, random_state=SEED)
    mr.fit(raw[train])
    # Reuse scratch disk space across serial fits. All rows are recomputed.
    z = np.lib.format.open_memmap(work / 'mrh_fold.npy', mode='w+',
                                  dtype=np.float32, shape=(len(train), N_MR))
    mr_scale = StandardScaler()

    def extract(idx):
        a = np.asarray(mr.transform(raw[idx]), dtype=np.float32)
        assert a.shape == (len(idx), N_MR) and np.isfinite(a).all()
        return a

    for s in _slices(len(train)):
        z[s] = extract(train[s])
        mr_scale.partial_fit(z[s])
    dims = 1 + x.shape[1] + N_MR + N_HYDRA

    def matrix(idx, mr_features):
        out = np.empty((len(idx), dims), dtype=np.float64)
        out[:, 0] = 1.
        out[:, 1:41] = desc.transform(x[idx])
        out[:, 41:41+N_MR] = mr_scale.transform(mr_features)
        out[:, 41+N_MR:] = apply_scale(fixed[idx], sparse)
        return out

    with threadpool_limits(limits=jobs, user_api='blas'):
        coef = _weighted_ridge(lambda s: matrix(train[s], z[s]), 2.*y-1., w, dims)
        scores = np.empty(len(test))
        for s in _slices(len(test)):
            scores[s] = matrix(test[s], extract(test[s])) @ coef
    assert np.isfinite(scores).all()
    return scores
