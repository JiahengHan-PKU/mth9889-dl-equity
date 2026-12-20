"""Resampling indices of the stationary bootstrap (Politis and Romano, 1994)."""
import numpy as np


def stationary_bootstrap_indices(n: int, mean_block: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Draw index paths of the stationary bootstrap, fully vectorised.

    Each path is built from blocks of consecutive observations. Block lengths are geometric with mean
    ``mean_block`` and block starts are uniform on ``0..n-1``. Blocks wrap around the end of the sample, so every
    observation is drawn with the same probability. Using the same paths for several aligned series gives a
    paired bootstrap that keeps their cross-correlation.

    Args:
        n: Number of observations in the sample.
        mean_block: Expected block length in observations (1 gives the i.i.d. bootstrap).
        n_boot: Number of bootstrap paths.
        rng: NumPy random generator.

    Returns:
        Integer array of shape ``(n_boot, n)`` with values in ``0..n-1``.
    """
    if n < 1 or n_boot < 1:
        raise ValueError("n and n_boot must be positive")
    if mean_block < 1:
        raise ValueError("mean_block must be at least 1")
    t = np.arange(n)
    new_block = rng.random((n_boot, n)) < 1.0 / mean_block
    new_block[:, 0] = True
    last_start = np.maximum.accumulate(np.where(new_block, t, 0), axis=1)
    start_value = np.take_along_axis(rng.integers(0, n, size=(n_boot, n)), last_start, axis=1)
    return (start_value + (t - last_start)) % n
