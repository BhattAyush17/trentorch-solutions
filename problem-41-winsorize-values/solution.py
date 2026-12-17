import numpy as np

def solve(x, lower=0.05, upper=0.95):
    """Winsorize a numeric vector by clipping values to the supplied lower and upper quantiles (defaults 0.05 and 0.95)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("x must be a 1D numeric vector.")
    if arr.size == 0:
        raise ValueError("x cannot be empty.")
    if not (0.0 <= lower <= upper <= 1.0):
        raise ValueError("Quantiles must satisfy 0 <= lower <= upper <= 1.")

    lo, hi = np.quantile(arr, [lower, upper])
    return np.clip(arr, lo, hi)
    pass
