import numpy as np


def solve(p):
    # TODO: Return the Shannon entropy (base 2) of the positive entries of p.
    p = np.asarray(p, dtype=float)

    if p.ndim != 1:
        raise ValueError("Input must be one-dimensional")

    if p.size == 0:
        raise ValueError("Input cannot be empty")

    if np.any(p < 0):
        raise ValueError("Probabilities cannot be negative")

    if not np.isclose(np.sum(p), 1.0):
        raise ValueError("Probabilities must sum to 1")

    p = p[p > 0]

    return float(-np.sum(p * np.log2(p)))
