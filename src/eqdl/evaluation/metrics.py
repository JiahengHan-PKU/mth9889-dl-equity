"""Performance metrics of a return series."""
from typing import Dict, Optional

import numpy as np
import pandas as pd


def to_weekly(daily: pd.Series) -> pd.Series:
    """Compound daily returns into Monday-to-Friday weeks."""
    return (1 + daily).groupby(daily.index.to_period("W-FRI")).prod() - 1


def performance(returns: pd.Series, rf: pd.Series, periods: float = 252, turnover: Optional[float] = None,
                cost_per_year: Optional[float] = None) -> Dict[str, float]:
    """Standard performance metrics.

    Sharpe and Sortino use returns in excess of the per-period risk-free rate. Sortino divides the mean excess
    return by the downside deviation ``sqrt(mean(min(excess, 0)^2))`` (Sortino and Price, 1994). Win rate is the
    share of periods with a positive return.

    Args:
        returns: Per-period returns.
        rf: Per-period risk-free rate on the same index.
        periods: Periods per year.
        turnover: Optional average turnover per rebalance, copied into the output.
        cost_per_year: Optional annual cost drag, copied into the output.

    Returns:
        Dict with CAGR, Volatility, Sharpe, Sortino, Max Drawdown, Calmar, Win Rate (and the optional fields).
    """
    r = returns.dropna()
    ex = r - rf.reindex(r.index).fillna(0.0)
    years = len(r) / periods
    equity = (1 + r).cumprod()
    cagr = equity.iloc[-1] ** (1 / years) - 1
    dd = (equity / equity.cummax() - 1).min()
    downside = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    out = {"CAGR": cagr, "Volatility": r.std() * np.sqrt(periods),
           "Sharpe": ex.mean() / ex.std() * np.sqrt(periods),
           "Sortino": ex.mean() / downside * np.sqrt(periods) if downside > 0 else np.nan,
           "Max Drawdown": dd, "Calmar": cagr / abs(dd) if dd < 0 else np.nan, "Win Rate": (r > 0).mean()}
    if turnover is not None:
        out["Avg Turnover"] = turnover
    if cost_per_year is not None:
        out["Cost per Year"] = cost_per_year
    return out


def baseline_sortino(returns: pd.Series, rf_annual: float, periods: float = 52) -> float:
    """The baseline's Sortino (cell 32): (CAGR - rf) over the annualised std of the negative returns only."""
    r = returns.dropna()
    cagr = (1 + r).prod() ** (periods / len(r)) - 1
    return (cagr - rf_annual) / (r[r < 0].std() * np.sqrt(periods))
