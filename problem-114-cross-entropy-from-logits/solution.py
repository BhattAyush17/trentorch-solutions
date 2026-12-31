import numpy as np
from numpy.typing import ArrayLike


def solve(logits: ArrayLike, target: int) -> float:
    """
    Compute the categorical cross-entropy loss of one example from its raw logits and the
    index of the true class, using the log-sum-exp trick for stability.

    Returns:
        A non-negative float: logsum _j e^z_j-z_target.
    """
    z = np.asarray(logits, dtype=float)
    m = np.max(z)
    log_sum_exp = m + np.log(np.sum(np.exp(z - m)))
    return float(log_sum_exp - z[target])
    pass
