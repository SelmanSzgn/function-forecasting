"""Persistence: the last observed value of the target is repeated."""

import numpy as np


class Persistence:

    def fit(self, past, future, s, t):
        self.m2_ = len(t)
        return self

    def predict(self, past):
        return np.repeat(past[:, 0, -1:], self.m2_, axis=1)
