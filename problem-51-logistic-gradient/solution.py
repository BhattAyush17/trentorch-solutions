from typing import Any
import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike, y: ArrayLike, w: list[float]) -> tuple[Any, float]:
    """
    Compute the gradient of the mean logistic (cross-entropy) loss for a linear model with
    weights `w`, evaluated at bias b=0. The prediction is p=sigmoid(Xw) and the labels `y`
    are 0/1.

    Returns:
        A tuple `(grad_w, grad_b)`: a NumPy vector with one entry per feature, and a float.
        Both are averaged over the n rows.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=float)

    if X_arr.ndim != 2:
        raise ValueError(f"Expected X to be 2D (n, d), got shape {X_arr.shape}")
    if y_arr.ndim != 1:
        raise ValueError(f"Expected y to be 1D (n,), got shape {y_arr.shape}")
    if w_arr.ndim != 1:
        raise ValueError(f"Expected w to be 1D (d,), got shape {w_arr.shape}")
    n, d = X_arr.shape
    if y_arr.shape[0] != n:
        raise ValueError(f"Incompatible shapes: X has {n} rows, y has {y_arr.shape[0]}")
    if w_arr.shape[0] != d:
        raise ValueError(f"Incompatible shapes: X has {d} features, w has {w_arr.shape[0]}")

    z = X_arr @ w_arr
  
    p = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    error = p - y_arr
    grad_w = (X_arr.T @ error) / n
    grad_b = float(np.mean(error))

    return grad_w, grad_b
