"""Linear regression, least squares, ridge regression and full-batch GD."""
import numpy as np

class LinearRegression:
    def __init__(self, fit_intercept=False):
        self.fit_intercept = fit_intercept
        self.theta_ = None

    def _design(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-D")
        if self.fit_intercept:
            X = np.column_stack((np.ones(X.shape[0]), X))
        return X

    def fit(self, X, y):
        Xd = self._design(X); y = np.asarray(y, dtype=float).reshape(-1)
        if Xd.shape[0] != y.size:
            raise ValueError("X and y have incompatible sample counts")
        self.theta_ = np.linalg.lstsq(Xd, y, rcond=None)[0]
        return self

    def predict(self, X):
        if self.theta_ is None:
            raise RuntimeError("Call fit before predict")
        return self._design(X) @ self.theta_

def mse_loss(X, y, theta):
    residual = np.asarray(X, float) @ np.asarray(theta, float) - np.asarray(y, float)
    return float(residual @ residual / (2.0 * residual.size))

def mse_gradient(X, y, theta):
    X = np.asarray(X, float); y = np.asarray(y, float)
    return X.T @ (X @ theta - y) / y.size

def ridge_solution(X, y, lam=1.0, regularize_bias=False):
    """Solve (X'X + lam*R)theta=X'y; bias excluded by default."""
    X = np.asarray(X, float); y = np.asarray(y, float).reshape(-1)
    R = np.eye(X.shape[1])
    if not regularize_bias and X.shape[1] > 0 and np.allclose(X[:, 0], 1.0):
        R[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam * R, X.T @ y)

def gradient_descent(X, y, theta0=None, learning_rate=0.01, max_iter=10000, tol=None, record_every=1):
    """Full-batch GD on mean half-squared-error; returns theta and history."""
    X = np.asarray(X, float); y = np.asarray(y, float).reshape(-1)
    theta = np.zeros(X.shape[1]) if theta0 is None else np.asarray(theta0, float).copy()
    history = []
    for iteration in range(max_iter + 1):
        grad = mse_gradient(X, y, theta)
        if iteration % record_every == 0:
            history.append((iteration, mse_loss(X, y, theta), float(np.linalg.norm(grad))))
        if tol is not None and np.linalg.norm(grad) < tol:
            return theta, history, iteration, True
        if iteration == max_iter:
            break
        theta -= learning_rate * grad
    return theta, history, max_iter, False
