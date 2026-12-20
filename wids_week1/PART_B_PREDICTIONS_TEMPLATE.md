# Part B — Predict, then verify

Prediction (3–4 lines):

Prediction 1 — Ridge regression
I predict that ridge regularization (\(\lambda=1\)) will affect the coefficients of \(x_3\) and \(x_4\) more significantly than the other coefficients. This is because these features are highly correlated, making their individual OLS coefficients unstable. Ridge regularization should shrink their magnitudes substantially.

Prediction 2 — Logistic regression on separable data
I predict that gradient descent on linearly separable data will cause the parameter norm \(\|\theta\|\) to increase with iterations, even as the logistic loss decreases. Since the data is perfectly separable, the model can keep increasing the magnitude of its parameters to make predictions more confident. Thus, the loss approaches zero, but the parameter norm does not converge to a finite value.
