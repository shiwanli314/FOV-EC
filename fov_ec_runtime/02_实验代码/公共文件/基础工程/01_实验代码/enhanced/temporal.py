"""Temporal branch of the shared-field predictor, using only a finite observed prefix."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

WEIGHTS = Path(__file__).resolve().parent / "weights"
WINDOWS = (31, 46, 61, 76, 91)


def _unit(z):
    return z / np.maximum(abs(z), 1e-6)


def _smooth(z, width):
    cumulative = np.pad(z.cumsum(axis=1), ((0, 0), (1, 0)))
    return (cumulative[:, width:] - cumulative[:, :-width]) / width


def _geometry(z):
    """Preserve the trained column order: 25 motion, 84 path and 20 axis terms."""
    def mean(a):
        return a.mean(axis=1)

    w = z.shape[1]
    step = np.diff(z, axis=1)
    speed = abs(step)
    sm = _smooth(z, 10)
    u = sm[:, 3:] - sm[:, 3:4]
    dv = np.diff(sm[:, 2:], axis=1)
    r = abs(u)
    peak, last = r.max(axis=1), r[:, -1]
    vel, v0 = mean(speed), mean(abs(dv))
    dd = step[:, 11:]
    # The horizontal contribution appears twice in the source-axis proxy.
    horizontal = 2 * abs((1 + 1j) * dd.real + dv)
    lateral = 2 * abs(dd + dv)
    motion = [
        vel, mean(speed == 0), speed.std(axis=1), mean(abs(np.diff(step))),
        mean(np.sqrt(speed**2 + .5)), mean(np.maximum(speed - 1., 0)),
        mean(speed**2), v0, mean(lateral), abs(dv).std(axis=1), mean(abs(dv) < .1),
        mean(speed[:, 1:] * speed[:, :-1]), mean(abs(np.diff(speed))),
        mean(abs(step - np.roll(step, 1, axis=1))), mean(abs(np.diff(step, n=2))),
    ]
    motion.extend(mean(abs(_smooth(step, k))) for k in (2, 3, 5, 7, 9, 12, 14, 16, 19, 23))

    duration = w - 12
    path = [
        peak / duration, last / duration, (peak - last) / duration, peak, peak - last, last,
        r.argmax(axis=1) / duration, r.mean(axis=1) / (peak + .1), peak / (v0 * duration + .1),
        v0 / (vel + .1), last / (v0 * duration + .1), abs(z[:, -1]) / (w - 1),
        abs(z).max(axis=1) / (w - 1), mean(abs(np.diff(dv))), r.std(axis=1) / duration,
    ]
    anchor = _unit(u[:, -1])
    for k in (4, 8, 12, min(20, duration - 1)):
        chord = (u[:, -1] - u[:, -1 - k]) / k
        relative = chord * anchor.conj()
        past = r[:, :-k].max(axis=1)
        path.extend([
            abs(chord), relative.real, abs(relative.imag), (peak - past) / k, (last - past) / k,
            mean(abs(dv[:, -k:])), mean(speed[:, -k:]), mean(speed[:, :k]), mean(lateral[:, -k:]),
            abs(mean(_unit(dv[:, -k:]))), mean(abs(dv[:, :k])),
        ])
    for k in (1, 3, 5, 8, 12):
        for x in (dv, step):
            turn = _unit(x[:, k:]) * _unit(x[:, :-k]).conj()
            path.extend([mean(turn.real), abs(mean(turn.imag))])
    tail = dv[:, -1] * anchor.conj()
    path.extend([tail.real, abs(tail.imag), abs(tail), abs(mean(_unit(dv))), abs(mean(_unit(step)))])

    axis = [
        mean(horizontal), horizontal.std(axis=1), mean(horizontal[:, :8]), mean(horizontal[:, -8:]),
        mean(abs(step.real)), mean(abs(step.imag)), mean(abs(dd.real)), mean(abs(dd.imag)),
        mean(abs(dv.real)), mean(abs(dv.imag)), mean(step.real == 0), mean(step.imag == 0),
        mean(abs(np.diff(step.real))), mean(abs(np.diff(step.imag))), mean(np.sqrt(.5 + dd.real**2)),
        abs(dv[:, -1].real), abs(dv[:, -1].imag), abs(anchor.real),
        mean(abs(step.real * step.imag)), mean(step.real * step.imag),
    ]
    return np.column_stack(motion + path + axis).astype(np.float32)


def _patches(z):
    """Ten time intervals with 16 local motion features each."""
    w = z.shape[1]
    smoothed = _smooth(z, 5)
    smoothed -= smoothed[:, :1].copy()
    end = smoothed[:, -1:]
    normalized = smoothed * (end / np.maximum(abs(end), 1e-5)).conj()
    edges = np.arange(11) * (w - 5) // 10
    locations = normalized[:, edges]
    delta = np.diff(locations) / np.diff(edges)
    previous = np.roll(delta, 1, axis=1)
    previous[:, 0] = 0
    turn = delta * previous.conj() / (.1 + abs(delta) * abs(previous))
    parts = np.array_split(np.diff(z), 10, axis=1)

    def reduce_parts(fn):
        return np.stack([fn(piece) for piece in parts], axis=1)

    channels = [
        delta.real, delta.imag, abs(delta), turn.real, turn.imag,
        locations[:, 1:].real / (w - 5), locations[:, 1:].imag / (w - 5),
        abs(locations[:, 1:]) / (w - 5), np.diff(abs(locations)) / np.diff(edges),
        reduce_parts(lambda u: abs(u).mean(1)), reduce_parts(lambda u: abs(u).std(1)),
        reduce_parts(lambda u: abs(np.diff(u)).mean(1)), reduce_parts(lambda u: abs(u.real).mean(1)),
        reduce_parts(lambda u: abs(u.imag).mean(1)), reduce_parts(lambda u: abs(u.mean(1))),
        reduce_parts(lambda u: (abs(u) == 0).mean(1)),
    ]
    return np.stack(channels, axis=2).astype(np.float32)


def _inputs(xy, params):
    """Predict to a fixed 119-point horizon, regardless of subsequent track availability."""
    n, w, _ = xy.shape
    z = xy[..., 0] + 1j * xy[..., 1]
    z -= z[:, :1].copy()
    geom = _geometry(z)
    current = (geom[:, params["co"]] - params["mean"]) / params["scale"]
    estimated = current @ params["beta"] + params["bias"]
    v = estimated[:, 0].clip(15, 350)
    a = estimated[:, 2].clip(.2, 12)
    p = (geom[:, 7] * params["radial"]).clip(0, 320)
    s0 = geom[:, 28] * params["radial"] / 107
    now = geom[:, 30] * params["radial"] / 107
    windows = np.full(n, w)
    f, fs = (119 - windows) / 118, (119 - windows) / 107
    hints = [
        v, a, p, s0, now, f, fs, windows / 119, .32 * v - s0,
        (.32 * v - s0) / fs, (.32 * v - now) / fs, (now - s0) / fs, .71 * v - p,
        (v - 97) / (f + .21), (a - 3.5) / (f + .25), s0 / (v + 1), p / (v + 1),
        np.minimum((v - 97) / 15, (.32 * v - s0) / 10),
        np.minimum(v - 97, 12 * (a - 3.5)), (s0 - now) / (fs * 22),
    ]
    global_x = np.column_stack([geom, *hints]).astype(np.float32)
    global_x = (global_x - params["mu"]) / params["sd"]
    local_x = (_patches(z) - params["pm"]) / params["ps"]
    aux = np.column_stack([v, s0, a, p, f, fs]).astype(np.float32)
    return (torch.from_numpy(global_x.clip(-5, 5)), torch.from_numpy(local_x.clip(-5, 5)),
            torch.from_numpy(aux))


def _forward(global_x, adjacent, aux, weights):
    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    local = F.silu(linear(adjacent, "conv.0"))
    local = F.silu(linear(local, "conv.2"))
    pooled = torch.cat([global_x, local.mean(1), local.amax(1), local[:, -1]], dim=1)
    hidden = F.silu(linear(pooled, "embed.0"))
    u = linear(F.silu(linear(hidden, "head.0")), "head.2")
    v0, s0, a0, p0, f, fs = aux.unbind(1)
    v = v0 + f * 23 * u[:, 0]
    s = s0 + fs * 24 * F.softplus(u[:, 1] - .15)
    a = a0 + f * 1.1 * u[:, 2]
    p = p0 + fs * 20 * u[:, 3]
    gaps = torch.stack([v - 97, .32 * v - s, a - 3.5, .71 * v - p], dim=1)
    scales = torch.stack([4 + f * 21, 2 + fs * 16, .20 + .92 * f, 3 + fs * 17], dim=1)
    widths = scales * (.08 + F.softplus(u[:, 4:8] - .5))
    log_pass = F.logsigmoid(gaps / widths).sum(1).clamp(max=-1e-6)
    joint = log_pass - torch.log(-torch.expm1(log_pass))
    return .72 * (joint + u[:, 8]) + .15 * joint + .13 * u[:, 9]


class TemporalBranch:
    """Preloaded weights for a single study fold. predict returns raw temporal logits."""

    def __init__(self, fold):
        if isinstance(fold, (bool, np.bool_)) or not isinstance(fold, (int, np.integer)) or fold not in range(5):
            raise ValueError("TemporalBranch requires a study fold in 0..4")
        self.fold = int(fold)
        with np.load(WEIGHTS / f"stack_{self.fold}.npz", allow_pickle=False) as stack:
            if int(stack["fold"]) != fold or tuple(stack["windows"]) != WINDOWS:
                raise ValueError("Mismatched temporal fusion weights")
            self.heads = dict(zip(WINDOWS, stack["heads"], strict=True))
            self.ctx = dict(zip(WINDOWS, stack["ctx"], strict=True))
            self.cut = float(stack["cut"])
        with np.load(WEIGHTS / f"temporal_{self.fold}.npz", allow_pickle=False) as pack:
            if int(pack["fold"]) != fold:
                raise ValueError("Mismatched temporal network weights")
            self._params = {k: pack[k] for k in pack.files if "." not in k}
            tensors = {k: torch.from_numpy(pack[k]) for k in pack.files if "." in k}
        self._models = [
            [{k: val[seed, epoch] for k, val in tensors.items()} for epoch in range(3)]
            for seed in range(3)
        ]

    @torch.inference_mode()
    def predict(self, xy):
        """Score a finite N x W x 2 array, ending exactly at the observed checkpoint."""
        xy = np.ascontiguousarray(xy, dtype=np.float64)
        if xy.ndim != 3 or xy.shape[1] not in WINDOWS or xy.shape[2] != 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite N x W x 2 coordinates, W in 31, 46, 61, 76, 91")
        if not len(xy):
            return np.empty(0, dtype=np.float32)
        global_x, patches, aux = _inputs(xy, self._params)
        adjacent = torch.cat([patches[:, :-2], patches[:, 1:-1], patches[:, 2:]], dim=2)
        outputs = []
        for copies in self._models:
            logits = [_forward(global_x, adjacent, aux, model).numpy() for model in copies]
            outputs.append(np.mean(logits, axis=0))
        return np.mean(outputs, axis=0)
