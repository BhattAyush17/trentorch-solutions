import numpy as np


def solve(y, pred):
  """Implement Precision Recall from the mathematical contract in README.md."""
  y_true = np.asarray(y, dtype=int)
  y_pred = np.asarray(pred, dtype=int)

  tp = np.sum((y_true == 1) & (y_pred == 1))
  fp = np.sum((y_true == 0) & (y_pred == 1))
  fn = np.sum((y_true == 1) & (y_pred == 0))

  precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
  recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

  return precision, recall
