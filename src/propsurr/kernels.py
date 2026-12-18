"""Stationary correlation functions used by the Gaussian-process surrogates."""
import numpy as np

SQRT5 = np.sqrt(5.0)


def scaled_sq_dist(A, B, length_scales):
    """Squared Euclidean distances between the rows of A and B after dividing each input by its length scale."""
    Za, Zb = A / length_scales, B / length_scales
    return np.sum(Za ** 2, 1)[:, None] + np.sum(Zb ** 2, 1)[None, :] - 2 * Za @ Zb.T


def correlation(d2, kernel):
    """Correlation for squared scaled distances d2: "se" (squared exponential) or "m52" (Matern 5/2)."""
    d2 = np.maximum(d2, 0)
    if kernel == "se":
        return np.exp(-0.5 * d2)
    if kernel == "m52":
        r = np.sqrt(d2)
        return (1 + SQRT5 * r + 5.0 / 3.0 * d2) * np.exp(-SQRT5 * r)
    raise ValueError(f"unknown kernel: {kernel!r}")
