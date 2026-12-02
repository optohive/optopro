"""Small numeric helpers. No cedalion, no I/O, so they are trivially testable."""

import numpy as np


def longest_nan_run(is_nan: np.ndarray) -> int:
    """Length of the longest run of consecutive True values in a 1-D boolean array."""
    if not is_nan.any():
        return 0
    padded = np.concatenate(([False], is_nan, [False])).astype(np.int8)
    edges = np.diff(padded)
    return int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max())


def longest_negative_run(values: np.ndarray) -> int:
    """Length of the longest run of consecutive values at or below zero in a 1-D
    array. Zero counts too: an intensity of zero has no logarithm either, so optical
    density cannot be computed from it. NaNs do not count; they are gaps, judged by
    longest_nan_run."""
    return longest_nan_run(np.asarray(values) <= 0)


def scholkmann_dpf(wavelengths, age: float) -> np.ndarray:
    """Differential pathlength factor — Scholkmann & Wolf 2013, doi:10.1117/1.JBO.18.10.105004."""
    wl = np.asarray(wavelengths, dtype=float)
    return 223.3 + 0.05624 * age**0.8493 - 5.723e-7 * wl**3 + 1.245e-3 * wl**2 - 0.9025 * wl


def check_band(band, sampling_rate: float) -> tuple[float, float]:
    """(fmin, fmax) of a filter's band in Hz, checked: a 0 means no bound on that side,
    so one of them must be above 0, fmin below fmax, and both below half the sampling
    rate, above which a recording holds no frequencies."""
    try:
        fmin, fmax = (float(f) for f in band)
    except (TypeError, ValueError):
        raise ValueError(f"band: (fmin, fmax) in Hz, e.g. (0.01, 0.5), not {band!r}") from None
    nyquist = sampling_rate / 2
    if fmin < 0 or fmax < 0 or (fmin == 0 and fmax == 0):
        raise ValueError(
            f"band {band!r} passes nothing through: (fmin, 0) is a "
            f"high-pass, (0, fmax) a low-pass, (fmin, fmax) a band-pass"
        )
    if fmax and fmin >= fmax:
        raise ValueError(
            f"band {band!r}: fmin must lie below fmax; for a high-pass "
            f"above {fmin:g} Hz write ({fmin:g}, 0)"
        )
    if max(fmin, fmax) >= nyquist:
        raise ValueError(
            f"band {band!r} reaches beyond {nyquist:g} Hz, half the "
            f"sampling rate ({sampling_rate:g} Hz): the recording holds no "
            f"faster frequencies"
        )
    return fmin, fmax
