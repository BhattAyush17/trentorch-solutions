import numpy as np

def solve(f, x, h=1e-05):
    x = np.asarray(x, dtype=float)
    x = x.flatten()

    y = np.asarray(f(x), dtype=float).flatten()
    jacobian = np.zeros((len(y), len(x)))

    for i in range(len(x)):
        x1 = x.copy()
        x2 = x.copy()

        x1[i] += h
        x2[i] -= h

        y1 = np.asarray(f(x1), dtype=float).flatten()
        y2 = np.asarray(f(x2), dtype=float).flatten()

        jacobian[:, i] = (y1 - y2) / (2 * h)

    return jacobian
