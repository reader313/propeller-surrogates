"""Prediction-only ensemble of fully connected networks, rebuilt from the arrays stored in a model file."""
import numpy as np


class MLPEnsemble:
    def __init__(self, members, activation, x_mean, x_std, y_mean, y_std):
        """members: list of (weights, biases), each a list of arrays per layer; hidden activation "tanh" or "silu"."""
        self.members = [([np.asarray(w, float) for w in W], [np.asarray(b, float) for b in b_]) for W, b_ in members]
        self.activation = str(activation)
        if self.activation not in ("tanh", "silu"):
            raise ValueError(f"unknown activation: {self.activation!r}")
        self.xm, self.xs = np.asarray(x_mean, float), np.asarray(x_std, float)
        self.ym, self.ys = np.asarray(y_mean, float), np.asarray(y_std, float)

    def _forward(self, W, b, X):
        h = X
        for k, (w, c) in enumerate(zip(W, b)):
            z = h @ w + c
            if k < len(W) - 1:
                h = z / (1 + np.exp(-z)) if self.activation == "silu" else np.tanh(z)
            else:
                h = z
        return h

    def predict(self, X):
        """Ensemble mean and standard deviation (ddof = 1) of the outputs at the rows of X."""
        Xn = (np.asarray(X, float) - self.xm) / self.xs
        P = np.array([self._forward(W, b, Xn) for W, b in self.members]) * self.ys + self.ym
        return P.mean(0), P.std(0, ddof=1)
