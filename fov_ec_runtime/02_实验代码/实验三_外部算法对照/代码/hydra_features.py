"""Multivariate HYDRA features for six-channel, 64-step observed prefixes.

Dempster, Schmidt & Webb, Data Mining and Knowledge Discovery 37 (2023),
1779–1805, https://doi.org/10.1007/s10618-023-00939-3
Multichannel design: https://github.com/angus924/hydra/blob/main/code/hydra_multivariate.py
Sparse scaling: https://github.com/angus924/hydra/blob/main/code/hydra.py

Independent CPU implementation. Compared with the authors' experimental
multivariate setting, this uses 24 groups instead of 64, a fixed NumPy RNG,
and explicit dilated patches.
"""
# The caller sets input units. Kernels and channel draws are data-independent.
from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import pad


SEED = 20261218
GROUPS = 24
K = 8
DILATIONS = (1, 2, 4)
DIM = GROUPS * K * len(DILATIONS) * 2


@lru_cache(maxsize=1)
def _bank():
    """One fixed bank for every batch, outer fold and calibration split."""
    rng = np.random.default_rng(SEED)
    plans = []
    for difference in (False, True):
        for d in DILATIONS:
            # Three channel draws with replacement per group.
            draws = rng.integers(6, size=(GROUPS // 2, 3))
            projection = np.eye(6, dtype=np.float32)[draws].sum(axis=1)
            kernels = rng.standard_normal((GROUPS // 2, 9, K), dtype=np.float32)
            kernels -= kernels.mean(axis=1, keepdims=True)
            kernels /= np.abs(kernels).sum(axis=1, keepdims=True)
            plans.append((difference, d, torch.from_numpy(projection),
                          torch.from_numpy(kernels)))
    return plans


def _compete(series, projection, kernels, dilation):
    # Each group computes correlations with its eight kernels at all positions.
    n, _, length = series.shape
    joined = torch.matmul(projection, series).transpose(0, 1)
    margin = 4 * dilation
    padded = pad(joined, (margin, margin))
    patches = padded.unfold(-1, 2 * margin + 1, 1)[..., ::dilation]
    corr = torch.bmm(patches.reshape(GROUPS // 2, n * length, 9), kernels)
    corr = corr.reshape(GROUPS // 2, n, length, K)
    best, winner = corr.max(dim=-1)
    loser = corr.argmin(dim=-1)
    # Weighted wins and unweighted losses are kept separately.
    bins = corr.new_zeros((GROUPS // 2, n, 2, K))
    bins[:, :, 0].scatter_add_(2, winner, best)
    bins[:, :, 1].scatter_add_(2, loser, torch.ones_like(best))
    return bins.transpose(0, 1).reshape(n, -1)


@torch.inference_mode()
def transform(x):
    """Return raw float32 HYDRA features, shape (len(x), 1152)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (6, 64) or not np.isfinite(x).all():
        raise ValueError("Expected finite data with shape (N, 6, 64)")
    out = np.empty((len(x), DIM), dtype=np.float32)
    for start in range(0, len(x), 256):
        raw = torch.from_numpy(x[start:start + 256])
        streams = (raw, raw.diff(dim=-1))
        columns = [_compete(streams[diff], p, w, d) for diff, d, p, w in _bank()]
        out[start:start + len(raw)] = torch.cat(columns, dim=1).numpy()
    return out


def fit_scale(train):
    """Estimate sparse-scaling statistics on one training partition only."""
    n = len(train)
    if n < 2:
        raise ValueError("At least two training samples are required")
    total, square, zeros = np.zeros((3, train.shape[1]), dtype=np.float64)
    for start in range(0, n, 512):
        positive = np.maximum(train[start:start + 512], 0).astype(np.float64)
        zeros += (positive == 0).sum(axis=0)
        square += positive.sum(axis=0)
        total += np.sqrt(positive).sum(axis=0)
    mu = total / n
    deviation = np.sqrt(np.maximum(0, square - total * mu) / (n - 1))
    return mu, deviation + (zeros / n) ** 4 + 1e-8


def apply_scale(x, params):
    """Preserve the sparse zero pattern when applying training statistics."""
    mu, denom = params
    out = np.empty(x.shape, dtype=np.float32)
    for start in range(0, len(x), 512):
        z = np.sqrt(np.maximum(x[start:start + 512], 0).astype(np.float64))
        out[start:start + len(z)] = np.where(z > 0, (z - mu) / denom, 0)
    return out
