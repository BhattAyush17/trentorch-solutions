import numpy as np


def fourier_coefficients(f, period, num_terms, num_samples=1024):
    """
    f: function taking a NumPy array of times, returning an array of the
        same shape; repeats every `period`
    period: the period of f (float > 0)
    num_terms: how many harmonics to compute (int >= 0)
    num_samples: evenly spaced times over one period, starting at t = 0

    Returns:
        (a0, a, b): a0 is a float and a, b are 1D arrays of length
        num_terms, so that f(t) is approximately
        a0/2 + sum(a[k-1]*cos(2*pi*k*t/period) + b[k-1]*sin(2*pi*k*t/period)).
    """
    t = np.linspace(0, period, num_samples, endpoint=False)
    y = np.asarray(f(t))

    a0 = 2 * np.mean(y)

    a = np.zeros(num_terms)
    b = np.zeros(num_terms)

    for k in range(1, num_terms + 1):
        angle = 2 * np.pi * k * t / period

        a[k - 1] = 2 * np.mean(y * np.cos(angle))
        b[k - 1] = 2 * np.mean(y * np.sin(angle))

    return float(a0), a, b


def fourier_series_eval(a0, a, b, period, t):
    """
    a0, a, b: as returned by fourier_coefficients
    period: the period of the function
    t: a float or a NumPy array of times

    Returns:
        The value of the series at t, with the same shape as t.
    """
    t = np.asarray(t)
    result = np.full_like(t, a0 / 2, dtype=float)

    for k in range(1, len(a) + 1):
        angle = 2 * np.pi * k * t / period

        result += (
            a[k - 1] * np.cos(angle)
            + b[k - 1] * np.sin(angle)
        )

    return result.item() if result.ndim == 0 else result


def dft(x):
    """
    x: 1D array-like of N samples

    Returns:
        The discrete Fourier transform of x as a complex array of length N,
        computed directly from the definition. Do not use np.fft.
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)

    n = np.arange(N)
    k = n.reshape((N, 1))

    matrix = np.exp(-2j * np.pi * k * n / N)

    return matrix @ x


def inverse_dft(spectrum):
    """
    spectrum: 1D complex array of length N, as returned by dft

    Returns:
        The inverse transform as a complex array of length N, computed
        directly from the definition. Do not use np.fft.
    """
    spectrum = np.asarray(spectrum, dtype=complex)
    N = len(spectrum)

    n = np.arange(N)
    k = n.reshape((N, 1))

    matrix = np.exp(2j * np.pi * k * n / N)

    return (matrix @ spectrum) / N


def dominant_frequency(x, sample_rate):
    """
    x: 1D real array of N samples
    sample_rate: samples per second (float > 0)

    Returns:
        The frequency in Hz of the strongest bin among bins 1 .. N // 2,
        ignoring the zero-frequency bin, as a float.
    """
    x = np.asarray(x)
    N = len(x)

    spectrum = dft(x)
    magnitudes = np.abs(spectrum[1:N // 2 + 1])

    dominant_bin = np.argmax(magnitudes) + 1

    return float(dominant_bin * sample_rate / N)
