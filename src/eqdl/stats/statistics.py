"""Vectorised statistics evaluated on bootstrap samples.

Every function maps an array of shape ``(..., n, k)`` (observations on axis -2, series on axis -1) to an array of
shape ``(..., k)``, so the original sample and a whole batch of bootstrap samples go through the same code.
"""
from typing import Callable, Union

import numpy as np

StatFn = Callable[[np.ndarray], np.ndarray]


def mean_stat(x: np.ndarray) -> np.ndarray:
    """Sample mean of each series, e.g. the mean weekly rank IC."""
    return x.mean(axis=-2)


def make_sharpe_stat(periods_per_year: float) -> StatFn:
    """Annualised Sharpe ratio of each series. Pass excess returns.

    Args:
        periods_per_year: 252 for daily, 52 for weekly returns.

    Returns:
        A statistic function in the format of this module.
    """
    scale = np.sqrt(periods_per_year)

    def sharpe_stat(x: np.ndarray) -> np.ndarray:
        return x.mean(axis=-2) / x.std(axis=-2, ddof=1) * scale

    return sharpe_stat


def resolve_statistic(statistic: Union[str, StatFn], periods_per_year: float) -> StatFn:
    """Turn a name ('mean', 'sharpe') or a callable into a statistic function."""
    if callable(statistic):
        return statistic
    if statistic == "mean":
        return mean_stat
    if statistic == "sharpe":
        return make_sharpe_stat(periods_per_year)
    raise ValueError(f"unknown statistic {statistic!r}")
