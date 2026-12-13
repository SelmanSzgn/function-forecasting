"""BLUP for the continuation of a function, ridge form.

Goldberg, Ritov and Mandelbaum (2014). Uses the target only.
"""

import numpy as np
from scipy.interpolate import BSpline

from .functional_regression import bspline_basis, gram


def segment_basis(x, knots, lo, hi, degree=3):
    inner = knots[(knots > lo) & (knots < hi)]
    seg = np.r_[[lo] * (degree + 1), inner, [hi] * (degree + 1)]
    return BSpline.design_matrix(x, seg, degree).toarray()


class Goldberg:
    """N: B-spline basis size, p: number of principal components,
    sigma2: ridge (noise) parameter."""

    def __init__(self, N, p, sigma2, n_quad=2000):
        self.N, self.p, self.sigma2, self.n_quad = N, p, sigma2, n_quad

    def fit(self, past, future, s, t):
        grid = np.r_[s, t]
        lo, cut, hi = grid[0], s[-1], grid[-1]
        knots = np.r_[[lo] * 3, np.linspace(lo, hi, self.N - 2), [hi] * 3]

        curves = np.hstack([past[:, 0], future])
        b = bspline_basis(grid, self.N, lo, hi)
        x = np.linalg.lstsq(b, curves.T, rcond=None)[0].T
        mu = x.mean(axis=0)
        cov = np.cov(x, rowvar=False)

        fine = np.linspace(lo, hi, self.n_quad)
        bq = bspline_basis(fine, self.N, lo, hi)
        w_val, w_vec = np.linalg.eigh(gram(bq, bq, fine))
        w_half = w_vec @ np.diag(np.sqrt(w_val)) @ w_vec.T
        val, vec = np.linalg.eigh(w_half @ cov @ w_half)
        order = np.argsort(val)[::-1][:self.p]
        self.L_ = val[order]
        A = np.linalg.solve(w_half, vec[:, order])

        def restrict(a, seg):
            q1 = np.linspace(seg[0], seg[1], self.n_quad)
            bs = segment_basis(q1, knots, *seg)
            f = bspline_basis(q1, self.N, lo, hi) @ a
            return np.linalg.lstsq(bs, f, rcond=None)[0]

        coefs = np.column_stack([mu, A])
        r1, r2 = restrict(coefs, (lo, cut)), restrict(coefs, (cut, hi))
        self.mu1_, self.A1_ = r1[:, 0], r1[:, 1:]
        self.mu2_, self.A2_ = r2[:, 0], r2[:, 1:]
        self.b1_ = segment_basis(s, knots, lo, cut)
        self.b2_ = segment_basis(t, knots, cut, hi)
        return self

    def predict(self, past):
        y1 = np.linalg.lstsq(self.b1_, past[:, 0].T, rcond=None)[0].T
        A1 = self.A1_
        M = A1.T @ A1 + self.sigma2 * np.diag(1 / self.L_)
        h = np.linalg.solve(M, A1.T @ (y1 - self.mu1_).T)
        return (self.mu2_[:, None] + self.A2_ @ h).T @ self.b2_.T
