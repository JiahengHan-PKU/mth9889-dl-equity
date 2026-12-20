"""Rolling Fama-French five-factor regressions for every stock and every day, in one batched solve."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FactorLoadings:
    """Rolling FF5 regression output. Values on day t use daily data from t - window + 1 to t inclusive.

    Attributes:
        alpha: Daily intercept, dates x tickers.
        beta: Array (dates, tickers, 5) of loadings on Mkt-RF, SMB, HML, RMW, CMA.
        resid_vol: Daily residual standard deviation in the window.
        n_obs: Number of observations used.
        dates, tickers: Labels of the first two axes.
    """
    alpha: pd.DataFrame
    beta: np.ndarray
    resid_vol: pd.DataFrame
    n_obs: pd.DataFrame
    dates: pd.DatetimeIndex
    tickers: pd.Index

    def beta_frame(self, k: int) -> pd.DataFrame:
        """Loading on factor k (0 = Mkt-RF, ..., 4 = CMA) as a dates x tickers frame."""
        return pd.DataFrame(self.beta[:, :, k], self.dates, self.tickers)


def rolling_ff5_betas(excess_return: pd.DataFrame, factors: pd.DataFrame, window: int = 252,
                      min_obs: int = 126) -> FactorLoadings:
    """OLS of each stock's excess return on a constant and the five factors over a trailing window.

    All regressions are solved at once from rolling sums of the cross-products. Each stock keeps its own
    missing-data pattern: a day enters a stock's regression only if the stock has a return that day.

    Args:
        excess_return: Daily total return minus RF, dates x tickers.
        factors: Daily factor returns (5 columns), same dates.
        window: Window length in trading days (252, one year).
        min_obs: Minimum number of observations in the window, otherwise NaN.

    Returns:
        A ``FactorLoadings``.
    """
    y = excess_return.to_numpy(dtype=float)
    f = factors.to_numpy(dtype=float)
    T, N = y.shape
    X = np.column_stack([np.ones(T), f])                                    # T x 6
    f_ok = np.isfinite(X).all(axis=1)                                       # days without factor data are skipped
    X[~f_ok] = 0.0
    m = np.isfinite(y) & f_ok[:, None]
    y0 = np.where(m, y, 0.0)

    def rolling(a):                                                         # sum over the trailing window, axis 0
        c = np.cumsum(a, axis=0)
        c[window:] = c[window:] - c[:-window]
        return c

    xx = rolling(m[:, :, None, None] * (X[:, None, :, None] * X[:, None, None, :]))   # T x N x 6 x 6
    xy = rolling(y0[:, :, None] * X[:, None, :])                                       # T x N x 6
    yy = rolling(y0 ** 2)
    n = rolling(m.astype(float))
    ok = n >= min_obs
    coef = np.full((T, N, 6), np.nan)
    A = xx[ok] + 1e-12 * np.eye(6)
    coef[ok] = np.linalg.solve(A, xy[ok][..., None])[..., 0]
    sse = yy - 2 * np.einsum("tnk,tnk->tn", coef, xy) + np.einsum("tnk,tnkl,tnl->tn", coef, xx, coef)
    resid_vol = np.sqrt(np.clip(sse, 0, None) / np.maximum(n - 6, 1))
    resid_vol[~ok] = np.nan
    idx, cols = excess_return.index, excess_return.columns
    return FactorLoadings(pd.DataFrame(coef[:, :, 0], idx, cols), coef[:, :, 1:],
                          pd.DataFrame(resid_vol, idx, cols), pd.DataFrame(n, idx, cols), idx, cols)
