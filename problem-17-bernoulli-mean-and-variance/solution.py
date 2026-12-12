import numpy as np

def solve(x):
    """Implement Bernoulli Mean and Variance."""

    x = np.asarray(x, dtype=float)

   
    if x.ndim != 1:
        raise ValueError("Input must be one-dimensional")

    if x.size == 0:
        raise ValueError("Input cannot be empty")

  
    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("Values must be either 0 or 1")

    mean = np.mean(x)
    variance = mean * (1 - mean)

    return mean, variance
