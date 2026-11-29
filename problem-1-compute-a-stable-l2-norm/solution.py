import numpy as np


def solve(x):
    """Implement Compute a Stable L2 Norm from the mathematical contract in README.md."""
    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError

    if not np.all(np.isfinite(x)):
        raise ValueError

    if x.size == 0:
        raise ValueError

    m = np.max(np.abs(x))

    if m == 0:
        return 0.0

    return float(m * np.sqrt(np.sum((x / m) ** 2)))
