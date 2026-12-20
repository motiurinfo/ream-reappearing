"""Integrated Gradients must sum to output(x) - output(baseline)."""
import numpy as np, run_followup as R
A, B, y, f, g = R.krono("pilot"); m = R.Net(A[:6000], y[:6000], 2, 0); X = A[6000:8000]; c = np.zeros(len(X), int)
lhs = m.phi(X, c).sum(1); rhs = m.out(m.z(X), c) - m.out(np.zeros((1, X.shape[1])), np.zeros(1, int))
print("IG completeness: mean |error|", np.abs(lhs - rhs).mean().round(4), "mean |output change|", np.abs(rhs).mean().round(3))
p = m.prob(X)[:, 1]; print("own forward pass matches sklearn:", np.allclose(1 / (1 + np.exp(-m.out(m.z(X), c))), p))
