import numpy as np

from _load import load_solution

correlation = load_solution("math-expectation-variance-covariance").correlation


def correlation_matrix(x: np.ndarray) -> np.ndarray:
    """
    x is (num_samples, num_features). Returns a (num_features,
    num_features) matrix where entry [i, j] is the correlation
    (03-probability/03-covariance-correlation's `correlation`, already
    provided above) between feature column i and feature column j.

    The diagonal is always 1.0 (every feature correlates perfectly
    with itself), and the matrix is symmetric (corr(i, j) == corr(j, i)).
    """
    num_features = x.shape[1]
    corr_matrix = np.eye(num_features)

    for i in range(num_features):
        for j in range(i + 1, num_features):
            corr = correlation(x[:, i], x[:, j])

            corr_matrix[i, j] = corr
            corr_matrix[j, i] = corr

    return corr_matrix


def most_correlated_pair(corr_matrix: np.ndarray) -> tuple[int, int]:
    """
    Given a correlation matrix, returns the (row, col) index of the
    single most correlated pair of DIFFERENT features (excluding the
    diagonal, which is always a trivial 1.0), by absolute value (a
    strong NEGATIVE correlation counts too).
    """
    num_features = corr_matrix.shape[0]

    abs_corr = np.abs(corr_matrix)
    np.fill_diagonal(abs_corr, -np.inf)

    row, col = np.unravel_index(
        np.argmax(abs_corr),
        abs_corr.shape
    )

    return (int(row), int(col))
