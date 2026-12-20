"""Analytical standard errors from autocovariances, used to cross-check the bootstrap.

A statistic theta_hat is first linearised through its influence function psi_t (delta method), so that
``theta_hat - theta ~ mean(psi)``. Its variance is then the long-run variance of psi divided by n, estimated from the
sample autocovariances gamma_k of psi with one of two kernels:

* Newey and West (1987), Bartlett weights ``1 - k / (L + 1)`` up to lag L.
* Stationary bootstrap (Politis and Romano, 1994), weights ``(1 - k / n) * (1 - 1 / b) ** k`` for mean block b.
  This is the variance the stationary bootstrap itself targets, so it should track the bootstrap curve.
"""
from typing import Sequence

import numpy as np
import pandas as pd


def influence_series(data: np.ndarray, statistic: str, periods_per_year: float = 52) -> np.ndarray:
    """Influence function of a statistic, or of the difference of the statistic between two columns.

    Args:
        data: Array ``(n, 1)`` for a one-sample statistic or ``(n, 2)`` for a paired difference (column 0 minus 1).
        statistic: 'mean' or 'sharpe' (annualised, data are excess returns).
        periods_per_year: Annualisation of the Sharpe ratio.

    Returns:
        Array ``(n,)`` whose mean is approximately ``theta_hat - theta``.
    """
    def one(x):
        if statistic == "mean":
            return x - x.mean()
        if statistic == "sharpe":
            mu, sd = x.mean(), x.std(ddof=1)
            d = x - mu
            return np.sqrt(periods_per_year) * (d / sd - mu / (2 * sd ** 3) * (d ** 2 - sd ** 2))
        raise ValueError(f"no influence function for {statistic!r}")

    psi = [one(data[:, j]) for j in range(data.shape[1])]
    return psi[0] if len(psi) == 1 else psi[0] - psi[1]


def autocovariances(psi: np.ndarray) -> np.ndarray:
    """Sample autocovariances gamma_0..gamma_{n-1} (divisor n), via FFT."""
    n = len(psi)
    d = psi - psi.mean()
    f = np.fft.rfft(d, 2 * n)
    return np.fft.irfft(f * np.conj(f))[:n] / n


def newey_west_se(gamma: np.ndarray, lag: int, n: int) -> float:
    """Standard error of the mean from autocovariances with Bartlett weights up to ``lag``."""
    k = np.arange(1, min(lag, n - 1) + 1)
    lrv = gamma[0] + 2 * np.sum((1 - k / (lag + 1)) * gamma[k])
    return float(np.sqrt(max(lrv, 0.0) / n))


def stationary_kernel_se(gamma: np.ndarray, mean_block: float, n: int) -> float:
    """Standard error of the mean implied by the stationary bootstrap with the given mean block length."""
    k = np.arange(1, n)
    lrv = gamma[0] + 2 * np.sum((1 - k / n) * (1 - 1 / mean_block) ** k * gamma[k])
    return float(np.sqrt(max(lrv, 0.0) / n))


def theoretical_se_curve(data: np.ndarray, statistic: str, grid: Sequence[int],
                         periods_per_year: float = 52) -> pd.DataFrame:
    """Analytical standard errors on a grid of lags (Newey-West) and mean block lengths (stationary kernel).

    Args:
        data: Array ``(n, 1)`` or ``(n, 2)`` as in ``influence_series``.
        statistic: 'mean' or 'sharpe'.
        grid: Lags and block lengths at which to evaluate.
        periods_per_year: Annualisation of the Sharpe ratio.

    Returns:
        DataFrame indexed by the grid with columns 'newey_west' and 'stationary_kernel'.
    """
    psi = influence_series(np.asarray(data, float), statistic, periods_per_year)
    n = len(psi)
    gamma = autocovariances(psi)
    return pd.DataFrame({"newey_west": [newey_west_se(gamma, int(g), n) for g in grid],
                         "stationary_kernel": [stationary_kernel_se(gamma, float(g), n) for g in grid]},
                        index=pd.Index(np.asarray(grid), name="lag_or_block"))
