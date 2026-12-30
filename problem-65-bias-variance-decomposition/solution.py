import numpy as np
from numpy.typing import ArrayLike


def solve(predictions: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """
    Estimate the bias and variance of a model from the predictions of several models (for
    example trained on different bootstrap samples) on the same observations. `predictions`
    has shape `(n_models, n_observations)` and `y` holds the true targets.

    Returns:
        A tuple `(squared_bias, variance)`. Squared bias is the mean over observations of
        (bar f(x)-y)^2, where bar f is the average prediction across models. Variance is the
        mean over observations of the (population, `ddof=0`) variance of the predictions
        across models.
    """
    preds = np.asarray(predictions, dtype=float)
    targets = np.asarray(y, dtype=float)

    mean_preds = np.mean(preds, axis=0)
    squared_bias = np.mean((mean_preds - targets) ** 2)
    variance = np.mean(np.var(preds, axis=0, ddof=0))

    return float(squared_bias), float(variance)
    pass
