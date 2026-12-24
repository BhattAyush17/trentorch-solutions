import numpy as np
from numpy.typing import ArrayLike


def solve(logits: ArrayLike, labels: ArrayLike) -> float:
    """
    Compute the mean binary cross-entropy from real-valued logits and 0/1 labels using a
    numerically stable formula that never evaluates the sigmoid directly.

    Returns:
        A non-negative Python float. Very large logits must not overflow.
    """
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=float)

    if z.shape != y.shape:
        raise ValueError(f"Shape mismatch: logits has shape {z.shape}, labels has shape {y.shape}")
    if z.size == 0:
        raise ValueError("Inputs cannot be empty")

 
    loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(loss))
    pass
