"""Multi-layer perceptron on the discretized past of all predictors."""

from sklearn.neural_network import MLPRegressor


class MLP:

    def __init__(self, width, depth, alpha, learning_rate, max_iter=500,
                 seed=0):
        self.params = dict(hidden_layer_sizes=(width,) * depth, alpha=alpha,
                           learning_rate_init=learning_rate,
                           max_iter=max_iter, random_state=seed)

    def fit(self, past, future, s, t):
        self.model_ = MLPRegressor(**self.params)
        self.model_.fit(past.reshape(len(past), -1), future)
        return self

    def predict(self, past):
        return self.model_.predict(past.reshape(len(past), -1))
