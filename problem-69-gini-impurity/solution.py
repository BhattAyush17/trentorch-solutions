import numpy as np
from numpy.typing import ArrayLike


def solve(counts: ArrayLike) -> float:
    """
    Compute the Gini impurity of a node from its class counts.

    Returns:
        A float in [0,1). Counts must be non-negative (otherwise `ValueError`). A node with
        no samples at all has impurity `0.0`.
    """
    c = np.asarray(counts, dtype=np.float64)
    if np.any(c < 0):
        raise ValueError("Counts must be non-negative.")

    total = c.sum()
    if total == 0:
        return 0.0

    probs = c / total
    return float(1.0 - np.sum(probs ** 2))
    pass
