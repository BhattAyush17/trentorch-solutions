import numpy as np


def importance_estimate(f, p_pdf, q_pdf, draws: np.ndarray) -> float:
    """
    f, p_pdf, q_pdf: vectorized functions of the draws
    draws: 1D array of samples taken from the proposal q

    Returns:
        mean(f(draws) * w) as a float, with w = p_pdf(draws) / q_pdf(draws).
    """
    weights = p_pdf(draws) / q_pdf(draws)
    weighted_values = f(draws) * weights

    return float(np.mean(weighted_values))


def self_normalized_estimate(f, p_pdf, q_pdf, draws: np.ndarray) -> float:
    """
    Returns sum(f(draws) * w) / sum(w) as a float, with the same weights
    as importance_estimate. Unchanged if p_pdf is multiplied by any
    positive constant.
    """
    weights = p_pdf(draws) / q_pdf(draws)
    weighted_values = f(draws) * weights

    return float(np.sum(weighted_values) / np.sum(weights))


def effective_sample_size(weights: np.ndarray) -> float:
    """
    weights: 1D array of non-negative weights, at least one positive

    Returns sum(weights) ** 2 / sum(weights ** 2) as a float.
    """
    return float(np.sum(weights) ** 2 / np.sum(weights ** 2))
