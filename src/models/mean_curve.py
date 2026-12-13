"""Mean curve: the mean future curve of the training set."""

import numpy as np


class MeanCurve:

    def fit(self, past, future, s, t):
        self.mean_ = future.mean(axis=0)
        return self

    def predict(self, past):
        return np.tile(self.mean_, (len(past), 1))
