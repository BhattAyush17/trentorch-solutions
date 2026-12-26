import numpy as np
from numpy.typing import ArrayLike


def solve(X: ArrayLike, y: ArrayLike, q: ArrayLike, k: int) -> float:
    """
    Predict a numeric target for a query point as the average target of its `k` nearest
    training rows (squared Euclidean distance). Distance ties are resolved in favour of the
    earlier training row.

    Returns:
        The prediction as a Python float.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    q_arr = np.asarray(q, dtype=float)

    dists = np.sum((X_arr - q_arr) ** 2, axis=1)
   
    nearest_idx = np.argsort(dists, kind="stable")[:k]

    return float(np.mean(y_arr[nearest_idx]))
