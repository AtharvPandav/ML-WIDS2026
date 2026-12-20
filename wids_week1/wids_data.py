"""WiDS 6.0 -- seeded data generators. Every mentee uses their OWN roll number.
Usage:  from wids_data import *;  X, y = w1_regression("23B1234")
Two mentees never get the same data, so answers differ and cannot be copied or looked up."""
import hashlib
import numpy as np

def seed_from_roll(roll):
    return int(hashlib.sha256(str(roll).strip().upper().encode()).hexdigest(), 16) % (2**32)

def get_rng(roll, week, extra=0):
    return np.random.default_rng([seed_from_roll(roll), week, extra])

# ------------------------------ Week 1 ------------------------------
def w1_regression(roll):
    """n=40, columns [1, x1, x2, x3, x4] with x4 ~ x3 (near-collinear). Returns X, y."""
    r = get_rng(roll, 1); n = 40
    x1, x2, x3 = r.normal(size=(3, n))
    x4 = x3 + 0.01 * r.normal(size=n)
    X = np.column_stack([np.ones(n), x1, x2, x3, x4])
    theta = r.integers(-3, 4, size=5).astype(float)
    sigma = r.uniform(0.5, 1.5)
    y = X @ theta + sigma * r.normal(size=n)
    return X, y

def w1_separable(roll):
    """n=60 linearly separable 2-D classes (with bias column). Returns X (60x3), y in {0,1}."""
    r = get_rng(roll, 1, 1); n = 60
    a = r.uniform(0, 2 * np.pi); c = 3.0 * np.array([np.cos(a), np.sin(a)])
    y = (np.arange(n) % 2).astype(float)
    P = np.where(y[:, None] == 1, c, -c) + 0.5 * r.normal(size=(n, 2))
    return np.column_stack([np.ones(n), P]), y

# ------------------------------ Week 2 ------------------------------
def w2_truth(roll):
    r = get_rng(roll, 2, 0)
    freq = r.choice([1.5, 2.0, 2.5, 3.0]); phase = r.uniform(0, np.pi)
    return (lambda x: np.sin(freq * np.pi * x + phase)), 0.3

def w2_sample(roll, k, n=30):
    """k-th independent training set (k=0,1,2,...); k=999999 is YOUR base dataset."""
    f, s = w2_truth(roll); r = get_rng(roll, 2, k + 1)
    x = r.uniform(-1, 1, n); return x, f(x) + s * r.normal(size=n)

def w2_sparse(roll):
    """n=50, d=20 standardized features; 4 true non-zero coefficients. Returns X, y."""
    r = get_rng(roll, 2, 500000); n, d = 50, 20
    X = r.normal(size=(n, d)); X = (X - X.mean(0)) / X.std(0)
    th = np.zeros(d); idx = r.choice(d, 4, replace=False)
    th[idx] = r.choice([-2, -1, 1, 2], 4) * 1.0
    return X, X @ th + 0.5 * r.normal(size=n)

# ------------------------------ Week 3 ------------------------------
def w3_quadratic(roll):
    """f(x)=0.5 x'Ax - b'x in R^5 with lambda_min=1 and condition number kappa in [20,200)."""
    r = get_rng(roll, 3); d = 5; kappa = int(r.integers(20, 200))
    Q, _ = np.linalg.qr(r.normal(size=(d, d)))
    lam = np.concatenate([[1.0, kappa], np.sort(r.uniform(1, kappa, d - 2))])
    return Q @ np.diag(lam) @ Q.T, r.normal(size=d)

def w3_logistic(roll):
    r = get_rng(roll, 3, 1); n, d = 500, 10
    X = r.normal(size=(n, d)); th = r.normal(size=d)
    y = (r.uniform(size=n) < 1 / (1 + np.exp(-X @ th))).astype(float)
    return X, y

# ------------------------------ Week 4 ------------------------------
def w4_mixture(roll):
    """n=300 points from a 3-component 2-D Gaussian mixture."""
    r = get_rng(roll, 4); mu = r.uniform(-4, 4, size=(3, 2)); z = r.integers(0, 3, 300)
    A = r.normal(size=(3, 2, 2)) * 0.5
    X = np.array([mu[k] + A[k] @ r.normal(size=2) for k in z]); return X

def w4_svm_toy(roll):
    """6 integer points in the plane, linearly separable. Returns X (6x2), y in {-1,+1}."""
    r = get_rng(roll, 4, 1)
    while True:
        P = r.integers(-5, 6, size=(6, 2)); y = np.array([1, 1, 1, -1, -1, -1])
        w = r.normal(size=2); b = r.normal()
        s = P @ w + b; yy = np.where(s > 0, 1, -1)
        if (yy == 1).sum() == 3 and len(np.unique(P, axis=0)) == 6 and np.min(np.abs(s)) > 0.3:
            return P, yy

def w4_pca(roll):
    r = get_rng(roll, 4, 2); n, d = 200, 5
    M = r.normal(size=(d, d)); return r.normal(size=(n, d)) @ M

def w4_nb(roll):
    """Toy bag-of-words: 12 docs, 6 words, 2 classes (6 each). Returns counts (12x6), labels, test doc."""
    r = get_rng(roll, 4, 3)
    rates = r.uniform(0.3, 4, size=(2, 6)); y = np.array([0] * 6 + [1] * 6)
    C = r.poisson(rates[y]); t = r.poisson(rates[r.integers(0, 2)]); return C, y, t

# ------------------------------ Week 5 ------------------------------
def w5_spiral(roll, n=600):
    """Two noisy spirals, 3 splits: train 300 / val 150 / test 150."""
    r = get_rng(roll, 5); m = n // 2
    t = np.sqrt(r.uniform(0.05, 1, m)) * 3 * np.pi
    s = np.column_stack([t * np.cos(t), t * np.sin(t)]) / 10
    X = np.vstack([s, -s]) + 0.06 * r.normal(size=(n, 2)); y = np.array([0] * m + [1] * m)
    p = r.permutation(n); X, y = X[p], y[p]
    return (X[:300], y[:300]), (X[300:450], y[300:450]), (X[450:], y[450:])

# ------------------------------ Week 6 ------------------------------
def w6_data(roll, n_train=40, n_test=2000, d=10, noise=0.5):
    r = get_rng(roll, 6); w = r.normal(size=d) / np.sqrt(d)
    Xtr = r.normal(size=(n_train, d)); Xte = r.normal(size=(n_test, d))
    return Xtr, Xtr @ w + noise * r.normal(size=n_train), Xte, Xte @ w
