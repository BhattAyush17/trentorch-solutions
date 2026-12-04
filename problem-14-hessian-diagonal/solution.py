import numpy as np


def solve(f, x, h=1e-05):
    """Implement Hessian Diagonal from the mathematical contract in README.md."""
    x = np.asarray(x, dtype=float)
    f_x = float(f(x))

    hessian_diag = np.zeros(x.size)

    for i in range(x.size):
        x_forward = x.copy()
        x_backward = x.copy()

        x_forward[i] += h
        x_backward[i] -= h

        f_forward = float(f(x_forward))
        f_backward = float(f(x_backward))

        hessian_diag[i] = (
            f_forward - 2 * f_x + f_backward
        ) / (h ** 2)

    return hessian_diag
