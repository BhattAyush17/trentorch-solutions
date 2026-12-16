import numpy as np


def solve(X, y, w, b, lam):
  """Compute mean squared prediction error plus lambda times the squared L2 norm of weights. The intercept is not penalized."""
  X_arr = np.asarray(X, dtype=float)
  y_arr = np.asarray(y, dtype=float)
  w_arr = np.asarray(w, dtype=float)

  preds = X_arr @ w_arr + float(b)
  mse = np.mean((y_arr - preds) ** 2)
  l2_penalty = float(lam) * np.sum(w_arr**2)

  return float(mse + l2_penalty)
