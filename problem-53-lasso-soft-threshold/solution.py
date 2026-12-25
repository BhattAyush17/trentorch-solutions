import numpy as np


def solve(z: float, lam: float) -> float:
    """
    Apply the soft-thresholding operator used by one coordinate-descent step of the lasso:
    shrink the value `z` toward zero by `lam`, and set it to exactly zero if |z|<=lambda.

    Returns:
        The shrunken value as a float (`0.0` when it is thresholded away). `lam` must be
        non-negative.
    """
    if lam < 0:
        raise ValueError(f"lam must be non-negative, got {lam}")

    if z > lam:
        return float(z - lam)
    if z < -lam:
        return float(z + lam)
    return 0.0
    pass
