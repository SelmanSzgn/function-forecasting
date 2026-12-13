"""Cycling data: loading and cleaning.

Output format: past (n, p+1, T), target future (n, H), grids s and t.
Channel 0 of past is the target, channels 1..p the covariates.
"""

import numpy as np
import rdata


def interpolate_nan(x):
    x = x.copy()
    idx = np.arange(x.shape[-1])
    for curve in x.reshape(-1, x.shape[-1]):
        bad = np.isnan(curve)
        if bad.any() and not bad.all():
            curve[bad] = np.interp(idx[bad], idx[~bad], curve[~bad])
    return x


def clean(x, names, bounds):
    x = x.copy()
    for j, name in enumerate(names):
        lo, hi = bounds.get(name, (-np.inf, np.inf))
        x[:, j][(x[:, j] < lo) | (x[:, j] > hi)] = np.nan
    return interpolate_nan(x)


def to_past_future(x, T):
    H = x.shape[-1] - T
    return x[:, :, :T], x[:, 0, T:], np.arange(T), np.arange(T, T + H)


def load_sessions(path, names, bounds):
    """Whole cleaned sessions, shape (n, len(names), duration)."""
    raw = rdata.read_rda(path)["cycling"]
    x = np.stack([np.asarray(raw[v], float) for v in names], axis=1)
    return clean(x, names, bounds)


def load_cycling(path, target, covariates, start, T, H, bounds):
    x = load_sessions(path, [target] + list(covariates), bounds)
    return to_past_future(x[:, :, start:start + T + H], T)
