import numpy as np


def solve(x, a, b):
    """Implement MAP Bernoulli Estimate."""

    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError("Input must be one-dimensional")

    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("Observations must be binary")

    if a < 1 or b < 1:
        raise ValueError("Prior parameters must be >= 1")

    alpha = a + np.sum(x)
    beta = b + len(x) - np.sum(x)

    if alpha > 1 and beta > 1:
        return (alpha - 1) / (alpha + beta - 2)

    if alpha <= 1 and beta > 1:
        return 0.0

    if alpha > 1 and beta <= 1:
        return 1.0

    raise ValueError("MAP estimate is not uniquely defined")
