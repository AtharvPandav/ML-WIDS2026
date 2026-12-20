"""Run the WiDS 6.0 Week 1 numerical experiments for the configured roll number."""
import json
import numpy as np
from wids_data import w1_regression, w1_separable
from mylib.utils import sigmoid, grad_check
from mylib.linear import ridge_solution, mse_loss, mse_gradient, gradient_descent

ROLL = "25B0904"  

def logistic_loss(X, y, theta):
    z = X @ theta
    return float(np.mean(np.logaddexp(0.0, z) - y * z))

def logistic_grad(X, y, theta):
    return X.T @ (sigmoid(X @ theta) - y) / len(y)

def run():
    np.set_printoptions(precision=8, suppress=True)
    X, y = w1_regression(ROLL)
    n, d = X.shape
    theta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ theta_ols
    cond = float(np.linalg.cond(X.T @ X))
    sigma2_mle = float(residual @ residual / n)
    sigma2_unbiased = float(residual @ residual / (n-d))
    theta_ridge = ridge_solution(X, y, lam=1.0, regularize_bias=False)
    ratio = np.divide(theta_ridge, theta_ols, out=np.full_like(theta_ols, np.nan), where=np.abs(theta_ols)>1e-14)
    L = float(np.linalg.eigvalsh(X.T @ X / n)[-1])
    theta_gd, hist, iters, converged = gradient_descent(X, y, learning_rate=1.0/L, max_iter=300000, tol=1e-6, record_every=1000)
    theta_unstable, _, _, _ = gradient_descent(X, y, learning_rate=2.1/L, max_iter=300, tol=None, record_every=300)

    Xs, ys = w1_separable(ROLL)
    theta_s = np.zeros(Xs.shape[1])
    checkpoints = {100, 1000, 10000}; sep = {}
    for step in range(1, max(checkpoints)+1):
        theta_s -= 0.5 * logistic_grad(Xs, ys, theta_s)
        if step in checkpoints:
            sep[str(step)] = {"theta_norm": float(np.linalg.norm(theta_s)), "loss": logistic_loss(Xs, ys, theta_s)}

    # Part D: original buggy code has (1) reversed gradient sign and (2) unstable logs.
    t0 = np.array([0.2, -0.3, 0.1])
    def buggy_loss(t):
        p = 1.0 / (1.0 + np.exp(-(Xs @ t)))
        return float(-np.mean(ys*np.log(p) + (1-ys)*np.log(1-p)))
    def buggy_grad(t):
        p = 1.0 / (1.0 + np.exp(-(Xs @ t)))
        return Xs.T @ (ys-p) / len(ys)  # wrong sign
    bug_before = grad_check(buggy_loss, buggy_grad, t0)
    def fixed_loss(t): return logistic_loss(Xs, ys, t)
    def fixed_grad(t): return logistic_grad(Xs, ys, t)
    bug_after = grad_check(fixed_loss, fixed_grad, t0)
    extreme_theta = 50.0 * np.ones(Xs.shape[1])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        buggy_extreme = buggy_loss(extreme_theta)
    fixed_extreme = fixed_loss(extreme_theta)

    result = {
        "roll": ROLL, "shapes": {"X": list(X.shape), "y": list(y.shape), "Xs": list(Xs.shape), "ys": list(ys.shape)},
        "A1_theta_ols": theta_ols.tolist(), "A1_suspicious_coefficients": "x3 and x4 (near-collinear columns)",
        "A2_condition_number_XtX": cond, "A3_sigma2_mle": sigma2_mle, "A3_sigma2_unbiased": sigma2_unbiased,
        "A4_theta_ridge_lambda_1": theta_ridge.tolist(), "A4_ridge_over_ols_ratio": ratio.tolist(),
        "A5_L": L, "A5_gd_iterations": iters, "A5_gd_converged": converged, "A5_final_gradient_norm": float(np.linalg.norm(mse_gradient(X,y,theta_gd))),
        "A5_norm_theta_after_300_eta_2.1_over_L": float(np.linalg.norm(theta_unstable)),
        "C_checkpoints": sep, "D_gradient_check_before": bug_before, "D_gradient_check_after": bug_after,
        "D_buggy_loss_at_50_ones": buggy_extreme, "D_fixed_loss_at_50_ones": fixed_extreme,
        "D_bug_explanations": ["The supplied gradient uses y-p, but the derivative of binary cross-entropy is X.T@(p-y)/n, so its sign is reversed.", "Computing log(sigmoid(z)) and log(1-sigmoid(z)) directly is numerically unstable when sigmoid rounds to 0 or 1; use logaddexp(0,z)-y*z."],
    }
    print(json.dumps(result, indent=2, allow_nan=True))
    with open("results.json", "w") as f: json.dump(result, f, indent=2, allow_nan=True)

if __name__ == "__main__": run()
