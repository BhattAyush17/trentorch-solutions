import numpy as np


def solve(y, scores):
  """Implement Linear SVM Hinge Loss from the mathematical contract in README.md."""
  y_arr = np.asarray(y, dtype=float)
  scores_arr = np.asarray(scores, dtype=float)

  if np.any(y_arr == 0):
    y_arr = np.where(y_arr == 0, -1.0, 1.0)

  losses = np.maximum(0.0, 1.0 - y_arr * scores_arr)
  return float(np.mean(losses))
