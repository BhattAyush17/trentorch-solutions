import numpy as np
from numpy.typing import ArrayLike


def solve(y: ArrayLike, pred: ArrayLike) -> int:
    """
    Build the 2 x 2 confusion matrix of binary labels and predictions. Rows are the
    **actual** class and columns are the **predicted** class.

    Returns:
        A 2 x 2 integer array `[[TN, FP], [FN, TP]]`.
    """
    y_arr = np.asarray(y, dtype=int)
    pred_arr = np.asarray(pred, dtype=int)

    if y_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y has {y_arr.shape}, pred has {pred_arr.shape}")

    tn = int(np.sum((y_arr == 0) & (pred_arr == 0)))
    fp = int(np.sum((y_arr == 0) & (pred_arr == 1)))
    fn = int(np.sum((y_arr == 1) & (pred_arr == 0)))
    tp = int(np.sum((y_arr == 1) & (pred_arr == 1)))

    return np.array([[tn, fp], [fn, tp]], dtype=int)
    pass
