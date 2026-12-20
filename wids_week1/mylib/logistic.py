"""Binary logistic regression using stable NumPy operations."""
import numpy as np
from .utils import sigmoid

class LogisticRegression:
    def __init__(self, l2=0.0, regularize_bias=False, learning_rate=0.1, max_iter=10000, tol=1e-8):
        self.l2 = float(l2); self.regularize_bias = regularize_bias
        self.learning_rate = float(learning_rate); self.max_iter = int(max_iter); self.tol = tol
        self.theta_ = None; self.loss_history_ = []

    def _penalty_mask(self, d):
        mask = np.ones(d)
        if not self.regularize_bias and d and self._has_bias:
            mask[0] = 0.0
        return mask

    def loss(self, X, y, theta):
        z = np.asarray(X, float) @ np.asarray(theta, float)
        y = np.asarray(y, float).reshape(-1)
        penalty = self.l2 * np.sum((self._mask * theta) ** 2) / 2.0
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + penalty)

    def gradient(self, X, y, theta):
        X = np.asarray(X, float); y = np.asarray(y, float).reshape(-1)
        p = sigmoid(X @ theta)
        return X.T @ (p - y) / y.size + self.l2 * self._mask * theta

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.size:
            raise ValueError("X must be 2-D and have same number of rows as y")
        if not np.all(np.isin(y, [0.0, 1.0])):
            raise ValueError("y must contain binary labels 0 and 1")
        self._has_bias = bool(X.shape[1] and np.allclose(X[:, 0], 1.0))
        self._mask = self._penalty_mask(X.shape[1])
        theta = np.zeros(X.shape[1]); self.loss_history_ = []
        for _ in range(self.max_iter):
            self.loss_history_.append(self.loss(X, y, theta))
            grad = self.gradient(X, y, theta)
            if self.tol is not None and np.linalg.norm(grad) < self.tol:
                break
            theta -= self.learning_rate * grad
        self.theta_ = theta
        return self

    def predict_proba(self, X):
        if self.theta_ is None: raise RuntimeError("Call fit before predict_proba")
        p = sigmoid(np.asarray(X, float) @ self.theta_)
        return np.column_stack((1.0 - p, p))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
