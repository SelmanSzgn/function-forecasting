"""XGBoost on the discretized past of all predictors, one output per
future time point."""

from xgboost import XGBRegressor


class XGBoost:

    def __init__(self, n_estimators, max_depth, learning_rate, seed=0):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=learning_rate, random_state=seed,
                           n_jobs=-1)

    def fit(self, past, future, s, t):
        self.model_ = XGBRegressor(**self.params)
        self.model_.fit(past.reshape(len(past), -1), future)
        return self

    def predict(self, past):
        return self.model_.predict(past.reshape(len(past), -1))
