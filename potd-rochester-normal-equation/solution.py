from typing import List, Tuple


def rochester_normal_equation(
    points: List[Tuple[float, float]], queries: List[float]
) -> Tuple[float, float, List[float]]:
    """
    points: list of (x, y) pairs.
    queries: x values to predict at.

    x_mean, y_mean are the means of the x's and y's.
    w1 = sum((x-x_mean)*(y-y_mean)) / sum((x-x_mean)**2), or 0 if that
    denominator is 0.
    w0 = y_mean - w1*x_mean.
    Return (w0, w1, [w0 + w1*q for q in queries]).
    """
    # TODO: compute centered sums, handle the all-x-equal case, then predict.
    x_values = [x for x, y in points]
    y_values = [y for x, y in points]

    x_mean = sum(x_values) / len(points)
    y_mean = sum(y_values) / len(points)

    numerator = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in points
    )

    denominator = sum(
        (x - x_mean) ** 2
        for x, y in points
    )

    w1 = numerator / denominator if denominator != 0 else 0.0
    w0 = y_mean - w1 * x_mean

    predictions = [w0 + w1 * q for q in queries]

    return w0, w1, predictions
    pass
