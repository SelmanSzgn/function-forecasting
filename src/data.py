"""Cycling data (loading and cleaning) and synthetic data.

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


# ------------------------------------------------------------ synthetic data
# Concurrent linear model on [0, duration), following the simulation design of
# Tamo Tchomgui et al. (Advances in Data Analysis and Classification, 2026,
# section 5.1), with time rescaled to u = t / duration in [0, 1):
#     X(t) = eta_0(u) + sum_l eta_l(u) Z_l(t) + noise,
#     Z_l(t) = xi_1 + log(10 + u) ** xi_2 + xi_3 sin(2 pi u / xi_4),
# with xi_1, xi_2, xi_3 ~ U[-2, 2] and xi_4 ~ U[0.25, 1] (U[-2, 2] in the
# article, which allows arbitrarily fast oscillations). The target and the
# covariates are observed with a Gaussian white noise.

ETA0_EXPONENT = 0.439                 # eta_0(u) = log(10 - 2 pi u) ** 0.439
SYNTHETIC_ETA = {                     # eta_l(u) = kappa_l sin(4 pi u / omega_l)
    "Z1": (-3.562, 0.228),
    "Z2": (-1.058, 2.641),
    "Z3": (-2.955, 4.462),
}
XI4_RANGE = (0.25, 1.0)


def synthetic_parameters(u):
    """Functional parameters eta_0, ..., eta_3 of the concurrent model."""
    return np.stack([np.log(10 - 2 * np.pi * u) ** ETA0_EXPONENT]
                    + [k * np.sin(4 * np.pi * u / w) for k, w in SYNTHETIC_ETA.values()])


def simulate_synthetic(n, duration, seed, noise_target=1.0, noise_covariates=0.25,
                       return_signal=False):
    """Observed curves (n, 4, duration) of X, Z1, Z2, Z3 on the grid
    t = 0, ..., duration - 1. With return_signal, also the noise-free target."""
    rng = np.random.default_rng(seed)
    u = np.arange(duration) / duration
    p = len(SYNTHETIC_ETA)
    xi = rng.uniform(-2, 2, (n, p, 3))
    xi4 = rng.uniform(*XI4_RANGE, (n, p))
    z = (xi[..., 0, None] + np.log(10 + u) ** xi[..., 1, None]
         + xi[..., 2, None] * np.sin(2 * np.pi * u / xi4[..., None]))
    eta = synthetic_parameters(u)
    signal = eta[0] + np.einsum("lt,nlt->nt", eta[1:], z)
    x = signal + noise_target * rng.standard_normal(signal.shape)
    z_obs = z + noise_covariates * rng.standard_normal(z.shape)
    curves = np.concatenate([x[:, None], z_obs], axis=1)
    return (curves, signal) if return_signal else curves


def load_synthetic(n, duration, seed, T, H, covariates, noise_target=1.0,
                   noise_covariates=0.25):
    """Same output as load_cycling. The curves are drawn once on
    [0, duration) and cut to [0, T + H), so that all the horizons and
    scenarios share the same trajectories."""
    names = ["X"] + list(SYNTHETIC_ETA)
    curves = simulate_synthetic(n, duration, seed, noise_target, noise_covariates)
    keep = [0] + [names.index(c) for c in covariates]
    return to_past_future(curves[:, keep, :T + H], T)
