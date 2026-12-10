import numpy as np


def solve(prior, likelihood_h1, likelihood_h0):
    """Implement Bayes Posterior from the mathematical contract in README.md."""

    probabilities = [prior, likelihood_h1, likelihood_h0]

    for p in probabilities:
        if not 0 <= p <= 1:
            raise ValueError("Probabilities must be between 0 and 1")

    numerator = prior * likelihood_h1

    denominator = (
        prior * likelihood_h1
        + (1 - prior) * likelihood_h0
    )

    if denominator == 0:
        raise ValueError("Evidence has zero probability")

    return float(numerator / denominator)
