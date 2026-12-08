import numpy as np


def gaussian_elimination_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solves the square linear system a @ x = b via Gaussian elimination
    WITH PARTIAL PIVOTING -- no np.linalg.inv/solve/pinv anywhere in
    here, this function IS the solver those hide.

    At each column, swap in the row (at or below the current one) with
    the largest-magnitude entry in that column before eliminating, then
    back-substitute once the matrix is upper-triangular.

    a: shape (n, n), guaranteed invertible.
    b: shape (n,).
    Returns x, shape (n,), solving a @ x == b.
    """
    # TODO: implement this, see the Theory tab for the rules.
    a = a.astype(float).copy()
    b = b.astype(float).copy()

    n = len(b)

    # Forward elimination with partial pivoting
    for i in range(n):
        pivot_row = i + np.argmax(np.abs(a[i:, i]))

        a[[i, pivot_row]] = a[[pivot_row, i]]
        b[[i, pivot_row]] = b[[pivot_row, i]]

        for j in range(i + 1, n):
            factor = a[j, i] / a[i, i]

            a[j, i:] -= factor * a[i, i:]
            b[j] -= factor * b[i]

    # Back substitution
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(a[i, i + 1:], x[i + 1:])) / a[i, i]

    return x


def ridge_regression_predict(
    input: np.ndarray, target: np.ndarray, lam: float, queries: np.ndarray
) -> np.ndarray:
    """
    Fits ridge regression via the closed-form normal equation, solved
    with your own gaussian_elimination_solve above (never
    np.linalg.inv/solve/pinv), then predicts for every row of `queries`.

    Convention (deliberately different from `Ridge Regression (L2)`):
    the bias column is appended as the LAST column of the augmented
    design matrix, and regularization applies to every dimension of the
    normal equation, including the bias -- no zeroing the last
    diagonal entry.

    input: shape (n, d) training features.
    target: shape (n,) training targets.
    lam: non-negative L2 regularization strength.
    queries: shape (m, d) feature rows to predict for.
    Returns predictions, shape (m,).
    """
    # TODO: implement this, see the Theory tab for the rules.
    x_aug = np.column_stack((input, np.ones(input.shape[0])))

    q_aug = np.column_stack((queries, np.ones(queries.shape[0])))

    identity = np.eye(x_aug.shape[1])

    weights = gaussian_elimination_solve(
        x_aug.T @ x_aug + lam * identity,
        x_aug.T @ target
    )

    return q_aug @ weights
