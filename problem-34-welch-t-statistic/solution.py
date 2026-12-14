import numpy as np


def solve(a, b):
    # TODO: Return Welch's t-statistic for two independent samples.
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    n_a = len(a)
    n_b = len(b)

    mean_a = np.mean(a)
    mean_b = np.mean(b)

    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)

    return (mean_a - mean_b) / np.sqrt(
        var_a / n_a + var_b / n_b
    )
    pass
