from typing import Any
import numpy as np
from numpy.typing import ArrayLike


def solve(y: ArrayLike, scores: ArrayLike) -> list[Any]:
    """
    List the ROC curve points obtained by using every distinct score as a decision threshold
    (predict positive when `score >= threshold`), going from the highest threshold to the
    lowest. `y` holds 0/1 labels.

    Returns:
        A list of `(fpr, tpr)` tuples, one per unique score in decreasing order of
        threshold. The curve's starting point (0,0) is not included. If a class is absent
        its rate is `0.0`.
    """
    y_arr = np.asarray(y, dtype=int)
    s_arr = np.asarray(scores, dtype=float)

    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))

    thresholds = np.unique(s_arr)[::-1]
    points: list[tuple[float, float]] = []

    for thr in thresholds:
        pred_pos = s_arr >= thr
        tp = np.sum((y_arr == 1) & pred_pos)
        fp = np.sum((y_arr == 0) & pred_pos)

        tpr = float(tp / n_pos) if n_pos > 0 else 0.0
        fpr = float(fp / n_neg) if n_neg > 0 else 0.0
        points.append((fpr, tpr))

    return points
pass
