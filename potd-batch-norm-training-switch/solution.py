from typing import List


def batch_norm_training_switch(
    x: List[float],
    mode: int,
    gamma: float,
    beta: float,
    eps: float,
    running_mean: float,
    running_var: float,
) -> List[float]:

    if mode == 1:
        mu = sum(x) / len(x)
        v = sum((xi - mu) ** 2 for xi in x) / len(x)
    else:
        mu = running_mean
        v = running_var

    return [
        ((xi - mu) / math.sqrt(v + eps)) * gamma + beta
        for xi in x
    ]
    """
    x: batch values. mode: 1 for training, 0 for inference.

    Training mode: mu, v = batch mean, batch population variance.
    Inference mode: mu, v = running_mean, running_var (ignore the
    batch's own statistics, even though the batch is given).
    Return [(x_i - mu) / sqrt(v + eps) * gamma + beta for each x_i].
    """
    # TODO: pick statistics by mode, then apply the affine normalization.
    pass
