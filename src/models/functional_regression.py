"""Penalized function-on-function regression with intercept."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import block_diag


def bspline_basis(x, n_basis, lo, hi, degree=3):
    inner = np.linspace(lo, hi, n_basis - degree + 1)
    knots = np.r_[[lo] * degree, inner, [hi] * degree]
    return BSpline.design_matrix(x, knots, degree).toarray()


def gram(f, g, x):
    return np.trapezoid(f[:, :, None] * g[:, None, :], x, axis=0)


class FunctionalRegression:
    """K, q: basis sizes of beta in t and s; h, lam: per predictor
    (scalar or list) basis size of the predictor and ridge weight."""

    def __init__(self, K, q, h, lam, n_quad=2000):
        self.K, self.q, self.h, self.lam = K, q, h, lam
        self.n_quad = n_quad

    def _features(self, past):
        u = [np.ones((len(past), 1))]
        for l, (theta, J) in enumerate(zip(self.theta_, self.J_)):
            c = np.linalg.lstsq(theta, past[:, l].T, rcond=None)[0].T
            u.append(c @ J)
        return np.hstack(u)

    def fit(self, past, future, s, t):
        n, n_pred, _ = past.shape
        K, q = self.K, self.q
        h = np.broadcast_to(self.h, n_pred)
        lam = np.broadcast_to(self.lam, n_pred)

        sq = np.linspace(s[0], s[-1], self.n_quad)
        tq = np.linspace(t[0], t[-1], self.n_quad)
        Bq = bspline_basis(sq, q, s[0], s[-1])
        psiq = bspline_basis(tq, K, t[0], t[-1])
        self.theta_ = [bspline_basis(s, hl, s[0], s[-1]) for hl in h]
        self.J_ = [gram(bspline_basis(sq, hl, s[0], s[-1]), Bq, sq)
                   for hl in h]
        self.psi_ = bspline_basis(t, K, t[0], t[-1])

        U = self._features(past)
        A = self.psi_[None, :, :, None] * U[:, None, None, :]
        A = A.reshape(n * len(t), -1)
        D = block_diag(0, *[lam_l * gram(Bq, Bq, sq) for lam_l in lam])
        P = np.kron(gram(psiq, psiq, tq), D)

        b = np.linalg.solve(A.T @ A + P, A.T @ future.ravel())
        self.b_ = b.reshape(K, -1)
        return self

    def predict(self, past):
        return self._features(past) @ self.b_.T @ self.psi_.T
