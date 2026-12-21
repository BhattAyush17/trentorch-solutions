from typing import Tuple


def gated_recurrent_update(
    x: float,
    h: float,
    wz: float,
    uz: float,
    bz: float,
    wr: float,
    ur: float,
    br: float,
    wh: float,
    uh: float,
    bh: float,
) -> Tuple[float, float, float, float]:
    """
    Scalar GRU cell step.

    z = sigmoid(wz*x + uz*h + bz)
    r = sigmoid(wr*x + ur*h + br)
    h_candidate = tanh(wh*x + uh*(r*h) + bh)
    h_prime = (1-z)*h + z*h_candidate

    Return (z, r, h_candidate, h_prime).
    """
    # TODO: compute z, r, h_candidate, h_prime using the equations above.
    import math

    def sigmoid(a: float) -> float:
        if a >= 0:
            return 1.0 / (1.0 + math.exp(-a))
        exp_a = math.exp(a)
        return exp_a / (1.0 + exp_a)

    z = sigmoid(wz * x + uz * h + bz)
    r = sigmoid(wr * x + ur * h + br)
    h_candidate = math.tanh(wh * x + uh * (r * h) + bh)
    h_prime = (1.0 - z) * h + z * h_candidate

    return (z, r, h_candidate, h_prime)
    pass
