"""Covariance of per-period returns for the optimiser."""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def baseline_cov(returns: pd.DataFrame, shrinkage: float = 0.2) -> pd.DataFrame:
    """What the baseline actually used (cell 24).

    The baseline calls ``CovarianceShrinkage(returns).ledoit_wolf()``, which expects prices, so it fails on every
    call and falls back to this manual estimate: 0.8 sample covariance plus 0.2 of its diagonal, plus a 1e-6 ridge,
    on the names without any missing value in the window.
    """
    clean = returns.dropna(axis=1, how="any")
    if clean.shape[1] < 2:
        return pd.DataFrame()
    cov = clean.cov().to_numpy()
    shrunk = (1 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov)) + 1e-6 * np.eye(cov.shape[0])
    return pd.DataFrame(shrunk, clean.columns, clean.columns)


def ledoit_wolf_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Ledoit and Wolf (2004) shrinkage towards a scaled identity, on returns, in per-period units.

    This is the estimator the baseline intended. It is not annualised (PyPortfolioOpt would multiply by 252).
    """
    clean = returns.dropna(axis=1, how="any")
    if clean.shape[1] < 2:
        return pd.DataFrame()
    cov = LedoitWolf().fit(clean.to_numpy()).covariance_
    return pd.DataFrame(cov, clean.columns, clean.columns)
