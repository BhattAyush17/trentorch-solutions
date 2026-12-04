from typing import List, Tuple


def quantization_round_trip(
    values: List[float], scale: float
) -> Tuple[List[int], List[float]]:
    """
    values: real values to quantize.
    scale: positive scale s.

    For each x: q = clip(round(x/s), -127, 127) using round-half-away-from-
    zero (never Python's banker's rounding), then x_hat = s*q.
    Return (quantized_ints, dequantized_floats).
    """
    # TODO: round half-away-from-zero, clip the integer code, then dequantize.
    quantized_ints = []
    dequantized_floats = []

    for x in values:
        scaled = x / scale

        if scaled >= 0:
            q = int(scaled + 0.5)
        else:
            q = int(scaled - 0.5)

        q = max(-127, min(127, q))

        quantized_ints.append(q)
        dequantized_floats.append(scale * q)

    return quantized_ints, dequantized_floats
    pass
