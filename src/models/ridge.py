"""Multi-output ridge regression on the discretized past of all
predictors."""

from sklearn.linear_model import Ridge as SkRidge


class Ridge:

    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, past, future, s, t):
        self.model_ = SkRidge(alpha=self.alpha)
        self.model_.fit(past.reshape(len(past), -1), future)
        return self

    def predict(self, past):
        return self.model_.predict(past.reshape(len(past), -1))
