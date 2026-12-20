"""Numerical utilities used by the Week 1 models."""
import numpy as np

def sigmoid(z):
    """Numerically stable logistic sigmoid, preserving scalar/array shape."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out.item() if out.ndim == 0 else out

def grad_check(f, grad, theta, h=1e-5):
    """Central-difference relative gradient error: ||ga-gn||/(||ga||+||gn||)."""
    theta = np.asarray(theta, dtype=float)
    numerical = np.zeros_like(theta)
    for j in range(theta.size):
        step = np.zeros_like(theta)
        step[j] = h
        numerical[j] = (f(theta + step) - f(theta - step)) / (2.0 * h)
    analytic = np.asarray(grad(theta), dtype=float)
    denom = np.linalg.norm(analytic) + np.linalg.norm(numerical)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(analytic - numerical) / denom)

def add_bias(X):
    """Add an intercept column to a 2-D feature matrix."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array")
    return np.column_stack((np.ones(X.shape[0]), X))
