"""Bootstrap replicates of a statistic under the stationary bootstrap."""
from typing import Callable

import numpy as np

from eqdl.stats.indices import stationary_bootstrap_indices

ThetaFn = Callable[[np.ndarray], np.ndarray]


def bootstrap_replicates(data: np.ndarray, theta_fn: ThetaFn, mean_block: float, n_boot: int, seed: int = 0,
                         max_bytes: float = 2e9) -> np.ndarray:
    """Evaluate ``theta_fn`` on ``n_boot`` stationary-bootstrap resamples of the rows of ``data``.

    All columns of ``data`` are resampled with the same index paths (paired bootstrap). Work is done in chunks so
    that one chunk of resampled data stays below ``max_bytes``. The same ``seed`` gives the same paths, so two calls
    with different ``theta_fn`` on the same data are evaluated on identical resamples.

    Args:
        data: Array of shape ``(n, k)``, rows are time, columns are aligned series without NaN.
        theta_fn: Maps ``(..., n, k)`` to ``(..., m)``, the m quantities of interest.
        mean_block: Expected block length in observations.
        n_boot: Number of resamples.
        seed: Seed of the random generator.
        max_bytes: Memory budget of one chunk of resampled data.

    Returns:
        Array of shape ``(n_boot, m)``.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or np.isnan(data).any():
        raise ValueError("data must be a 2-D array without NaN")
    n, k = data.shape
    rng = np.random.default_rng(seed)
    chunk = int(max(1, min(n_boot, max_bytes // (n * k * 8 * 2))))
    out = []
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = stationary_bootstrap_indices(n, mean_block, size, rng)
        out.append(np.atleast_2d(theta_fn(data[idx])).reshape(size, -1))
    return np.concatenate(out, axis=0)
