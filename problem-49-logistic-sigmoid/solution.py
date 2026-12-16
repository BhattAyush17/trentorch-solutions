import numpy as np


def solve(x):
  """Implement Logistic Sigmoid from the mathematical contract in README.md."""
  arr = np.asarray(x, dtype=float)
  out = np.empty_like(arr, dtype=float)

  pos_mask = arr >= 0
  neg_mask = ~pos_mask

  out[pos_mask] = 1.0 / (1.0 + np.exp(-arr[pos_mask]))
  exp_neg = np.exp(arr[neg_mask])
  out[neg_mask] = exp_neg / (1.0 + exp_neg)

  return float(out) if np.ndim(x) == 0 else out
