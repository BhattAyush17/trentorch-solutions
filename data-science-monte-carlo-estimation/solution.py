import numpy as np


def monte_carlo_mean(f, sampler, n: int, rng: np.random.Generator) -> tuple:
    """
    f: vectorized function, takes an array of draws and returns an array
    sampler: sampler(rng, n) returns a 1D array of n independent draws
    n: number of draws (n >= 2)

    Calls sampler exactly once. Returns (estimate, standard_error) as
    floats: the mean of f(samples) and its sample standard deviation
    (ddof=1) divided by sqrt(n).
    """
    samples = sampler(rng, n)
    values = f(samples)

    estimate = np.mean(values)
    standard_error = np.std(values, ddof=1) / np.sqrt(n)

    return (float(estimate), float(standard_error))


def estimate_pi(n: int, rng: np.random.Generator) -> float:
    """
    Draws x = rng.random(n) and then y = rng.random(n), counts the points
    with x**2 + y**2 <= 1 and returns 4 * count / n as a float.
    """
    x = rng.random(n)
    y = rng.random(n)

    inside_circle = (x ** 2 + y ** 2) <= 1

    count = np.sum(inside_circle)

    return float(4 * count / n)


def monte_carlo_integral(f, a: float, b: float, n: int, rng: np.random.Generator) -> float:
    """
    Draws u = rng.uniform(a, b, size=n) once and returns
    (b - a) * mean(f(u)) as a float. f is vectorized.
    """
    u = rng.uniform(a, b, size=n)

    estimate = (b - a) * np.mean(f(u))

    return float(estimate)


def samples_for_precision(std: float, target_se: float) -> int:
    """
    Returns the smallest integer n with std / sqrt(n) <= target_se.

    Raises:
        ValueError: if target_se <= 0.
    """
    if target_se <= 0:
        raise ValueError("target_se must be positive")

    n = (std / target_se) ** 2

    return int(np.ceil(n))
