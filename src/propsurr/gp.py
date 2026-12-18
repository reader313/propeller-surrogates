"""Prediction-only Gaussian-process models, rebuilt from the arrays stored in a model file.

GaussianProcess: one output, zero mean on standardised targets, ARD kernel plus white noise.
MultiTaskGP: one output shared by several tasks (here: propeller families), a shared kernel with a task covariance
matrix B plus one task-specific kernel per task.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .kernels import correlation, scaled_sq_dist


class GaussianProcess:
    def __init__(self, X, alpha, length_scales, signal_var, noise_var, y_mean, y_std, kernel):
        self.X = np.asarray(X, float)
        self.alpha = np.asarray(alpha, float)
        self.ell = np.asarray(length_scales, float)
        self.sf2, self.sn2 = float(signal_var), float(noise_var)
        self.ym, self.ys = float(y_mean), float(y_std)
        self.kernel = str(kernel)
        K = self._k(self.X, self.X) + self.sn2 * np.eye(len(self.X))
        self._chol = cho_factor(K, lower=True)

    def _k(self, A, B):
        return self.sf2 * correlation(scaled_sq_dist(A, B, self.ell), self.kernel)

    def predict(self, Xs):
        """Mean and standard deviation of the output at the rows of Xs."""
        Ks = self._k(np.asarray(Xs, float), self.X)
        mu = Ks @ self.alpha
        v = cho_solve(self._chol, Ks.T)
        var = np.maximum(self.sf2 - np.sum(Ks * v.T, 1), 0) + self.sn2
        return mu * self.ys + self.ym, np.sqrt(var) * self.ys


class MultiTaskGP:
    def __init__(self, X, task, alpha, length_scales, task_cov, task_var, task_length_scales, noise_var, y_mean, y_std,
                 kernel):
        self.X, self.t = np.asarray(X, float), np.asarray(task, int)
        self.alpha = np.asarray(alpha, float)
        self.ell = np.asarray(length_scales, float)
        self.B = np.asarray(task_cov, float)
        self.s2 = np.asarray(task_var, float)
        self.ellf = np.asarray(task_length_scales, float)
        self.sn2 = np.asarray(noise_var, float)
        self.ym, self.ys = np.asarray(y_mean, float), np.asarray(y_std, float)
        self.kernel = str(kernel)
        K = self._kfull(self.X, self.t, self.X, self.t) + np.diag(self.sn2[self.t]) + 1e-8 * np.eye(len(self.X))
        self._chol = cho_factor(K, lower=True)

    def _corr(self, A, B, ell):
        return correlation(scaled_sq_dist(A, B, ell), self.kernel)

    def _kfull(self, A, ta, B, tb):
        K = self.B[ta][:, tb] * self._corr(A, B, self.ell)
        for k in range(len(self.s2)):
            ia, ib = np.where(ta == k)[0], np.where(tb == k)[0]
            if len(ia) and len(ib):
                K[np.ix_(ia, ib)] += self.s2[k] * self._corr(A[ia], B[ib], self.ellf[k])
        return K

    def predict(self, Xs, task):
        """Mean and standard deviation of the output at the rows of Xs for the given task index (scalar or per row)."""
        Xs = np.asarray(Xs, float)
        ts = np.broadcast_to(np.asarray(task, int), (len(Xs),))
        Ks = self._kfull(Xs, ts, self.X, self.t)
        mu = Ks @ self.alpha
        v = cho_solve(self._chol, Ks.T)
        prior = self.B[ts, ts] + self.s2[ts]
        var = np.maximum(prior - np.sum(Ks * v.T, 1), 0) + self.sn2[ts]
        return mu * self.ys[ts] + self.ym[ts], np.sqrt(var) * self.ys[ts]
