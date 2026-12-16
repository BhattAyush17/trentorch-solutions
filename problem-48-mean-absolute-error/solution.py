import numpy as np


def solve(y_true, y_pred):
  """Compute mean absolute error between aligned numeric targets and predictions."""
  y_true_arr = np.asarray(y_true, dtype=float)
  y_pred_arr = np.asarray(y_pred, dtype=float)
  return float(np.mean(np.abs(y_true_arr - y_pred_arr)))
