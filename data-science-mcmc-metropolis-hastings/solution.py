import numpy as np
from collections.abc import Callable
from typing import Any


def metropolis_hastings(
    log_target: Callable[..., Any],
    x0: float,
    n_steps: int,
    step_size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """
    log_target: function of a float returning the log density up to a
        constant (may return -inf outside the support)
    x0: starting point with log_target(x0) > -inf

    Each step draws step = rng.normal() and then u = rng.random(), in
    that order, proposes x_new = x + step_size * step and accepts when
    log(u) < log_target(x_new) - log_target(x). Records the state after
    each decision (a rejection repeats the previous value); x0 is not
    recorded.

    Returns:
        (samples, acceptance_rate): a float array of length n_steps and
        the fraction of accepted proposals as a float.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")

    samples = np.empty(n_steps, dtype=float)
    if n_steps == 0:
        return samples, 0.0

    x = float(x0)
    log_px = float(log_target(x))
    accepted = 0

    for t in range(n_steps):
        step = rng.normal()
        u = rng.random()
        x_new = x + step_size * step
        log_p_new = float(log_target(x_new))

        if np.isfinite(log_p_new) and np.log(u) < (log_p_new - log_px):
            x = x_new
            log_px = log_p_new
            accepted += 1

        samples[t] = x

    return samples, accepted / n_steps


def burn_in_and_thin(samples: np.ndarray, burn_in: int, thin: int) -> np.ndarray:
    """Returns samples[burn_in::thin] as a new array."""
    if thin <= 0:
        raise ValueError("thin must be a positive integer.")
    arr = np.asarray(samples)
    return np.array(arr[burn_in::thin], copy=True)


def autocorrelation(samples: np.ndarray, lag: int) -> float:
    """
    Returns sum((x[t] - m) * (x[t + lag] - m)) / sum((x[t] - m) ** 2),
    with m the sample mean and t from 0 to n - lag - 1 in the numerator.
    1.0 at lag 0. Returns 0.0 if the sample has zero variance.
    """
    x = np.asarray(samples, dtype=float)
    n = x.shape[0]
    if lag < 0 or lag >= n:
        raise ValueError("lag must satisfy 0 <= lag < len(samples).")

    centered = x - np.mean(x)
    denom = float(np.dot(centered, centered))
    if denom == 0.0:
        return 0.0
    if lag == 0:
        return 1.0

    numer = float(np.dot(centered[: n - lag], centered[lag:]))
    return numer / denom


def mcmc_effective_sample_size(samples: np.ndarray, max_lag: int) -> float:
    """
    Returns n / (1 + 2 * sum(rho_k)) with rho_k the autocorrelation at
    lag k, summing k = 1, 2, ... up to max_lag and stopping before the
    first negative autocorrelation. The result is clipped to [1, n].
    """
    x = np.asarray(samples, dtype=float)
    n = x.shape[0]
    if n == 0:
        return 0.0

    upper = min(max_lag, n - 1)
    rho_sum = 0.0
    for k in range(1, upper + 1):
        rho_k = autocorrelation(x, k)
        if rho_k < 0.0:
            break
        rho_sum += rho_k

    tau = 1.0 + 2.0 * rho_sum
    ess = n / tau
    return float(np.clip(ess, 1.0, float(n)))
