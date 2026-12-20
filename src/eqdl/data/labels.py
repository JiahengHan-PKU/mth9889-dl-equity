"""Forward labels aligned with execution: a signal formed at the close of day t is traded at the close of t + lag.

With ``lag = 1`` and ``horizon = 5`` the label of day t covers the returns of days t + 2 to t + 6, i.e. from the
close of t + 1 to the close of t + 6, exactly the period a position opened at the close of t + 1 and held for five
days earns.
"""
import numpy as np
import pandas as pd

from eqdl.data.betas import FactorLoadings


def _forward_window_sum(x: pd.DataFrame, lag: int, horizon: int) -> pd.DataFrame:
    """Sum of x over days t + lag + 1 .. t + lag + horizon, NaN if any day is missing or beyond the sample."""
    s = x.rolling(horizon, min_periods=horizon).sum()
    return s.shift(-(lag + horizon))


def forward_residual_return(excess_return: pd.DataFrame, factors: pd.DataFrame, loadings: FactorLoadings,
                            lag: int = 1, horizon: int = 5) -> pd.DataFrame:
    """FF5 residual return over the trading window of a signal formed at t.

    ``y_{i,t} = sum_{d=t+lag+1}^{t+lag+horizon} (r_{i,d} - rf_d - beta_{i,t}' f_d)``, with the betas of day t
    (estimated on data up to t only). Only the realised returns lie in the future.

    Args:
        excess_return: Daily total return minus RF.
        factors: Daily factor returns (5 columns).
        loadings: Rolling betas from ``rolling_ff5_betas``.
        lag: Execution lag in trading days.
        horizon: Holding horizon in trading days.

    Returns:
        Dates x tickers frame of residual returns, NaN where the window is incomplete.
    """
    ex_sum = _forward_window_sum(excess_return, lag, horizon)
    f_sum = factors.rolling(horizon, min_periods=horizon).sum().shift(-(lag + horizon)).to_numpy()
    systematic = np.einsum("tnk,tk->tn", loadings.beta, f_sum)
    return ex_sum - systematic


def forward_total_return(total_return: pd.DataFrame, lag: int = 1, horizon: int = 5) -> pd.DataFrame:
    """Compounded total return over days t + lag + 1 .. t + lag + horizon."""
    log_sum = _forward_window_sum(np.log1p(total_return), lag, horizon)
    return np.expm1(log_sum)


def realized_residual(excess_return: pd.DataFrame, factors: pd.DataFrame, loadings: FactorLoadings) -> pd.DataFrame:
    """Daily residual of day d with the betas of day d - 1, so the value is known at the close of d.

    Used as an input feature (residual momentum, residual reversal), never as a label.
    """
    beta_prev = np.roll(loadings.beta, 1, axis=0)
    beta_prev[0] = np.nan
    return excess_return - np.einsum("tnk,tk->tn", beta_prev, factors.to_numpy())
