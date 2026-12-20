"""The 21 features of the instructor's baseline, computed on a periodic price series.

The formulas follow the baseline notebook (cells 16 and 17) with two vectorisations that give the same values:
the 12-period return autocorrelation (named ``ret_vol_corr`` in the baseline) uses a rolling correlation of the
return with its own lag instead of ``rolling.apply``, and the FF5 betas come from the batched rolling regression.
All lookbacks are in periods. On the weekly calendar a period is one week, as in the baseline. For the daily
rolling book the same weekly definitions are evaluated every day on the five-trading-day series that ends that day
(``rolling_weekly_features``), so the economic content of each feature is unchanged.
"""
from typing import Dict

import numpy as np
import pandas as pd

from eqdl.data.betas import rolling_ff5_betas
from eqdl.data.raw import FF_COLS

FEATURE_NAMES = ["mom_4w", "mom_12w", "mom_26w", "mom_52w", "rev_1w", "rev_2w", "vol_4w", "vol_12w", "vol_26w",
                 "vol_change", "ret_autocorr_12w", "rsi_14", "bb_position", "macd_signal", "dist_ma_10",
                 "dist_ma_50", "beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma"]


def ff5_regression(returns: pd.DataFrame, ff: pd.DataFrame, window: int = 52, min_obs: int = 26):
    """Baseline FF5 regression on periodic returns. Row t uses periods t - window .. t - 1 (excludes t).

    Returns:
        (alpha, betas) where betas is a dict of five frames. Both are NaN for the first ``window`` periods, as in
        the baseline loop that starts at index ``window``.
    """
    ex = returns.sub(ff["RF"], axis=0)
    L = rolling_ff5_betas(ex, ff[FF_COLS], window=window, min_obs=min_obs)
    alpha = L.alpha.shift(1)
    alpha.iloc[:window] = np.nan
    betas = {}
    for k, name in enumerate(["beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma"]):
        b = L.beta_frame(k).shift(1)
        b.iloc[:window] = np.nan
        betas[name] = b
    return alpha, betas


def baseline_features(prices: pd.DataFrame, ff: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """The 21 baseline features on a periodic price panel (one row per period).

    Args:
        prices: Price or total-return index per period, dates x tickers.
        ff: Factor returns per period (Mkt-RF, SMB, HML, RMW, CMA, RF), compounded over each period.

    Returns:
        Dict of feature name to dates x tickers frame, in ``FEATURE_NAMES`` order.
    """
    returns = prices.pct_change(fill_method=None)
    f = {}
    for n in (4, 12, 26, 52):
        f[f"mom_{n}w"] = prices.pct_change(n, fill_method=None)
    f["rev_1w"] = -returns
    f["rev_2w"] = -prices.pct_change(2, fill_method=None)
    for n in (4, 12, 26):
        f[f"vol_{n}w"] = returns.rolling(n).std()
    f["vol_change"] = f["vol_4w"] / f["vol_12w"].replace(0, np.nan)
    f["ret_autocorr_12w"] = returns.rolling(11, min_periods=3).corr(returns.shift(1))
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    mean20, sd20 = prices.rolling(20).mean(), prices.rolling(20).std()
    f["bb_position"] = (prices - (mean20 - 2 * sd20)) / (4 * sd20).replace(0, np.nan)
    macd = prices.ewm(span=12, adjust=False).mean() - prices.ewm(span=26, adjust=False).mean()
    f["macd_signal"] = (macd - macd.ewm(span=9, adjust=False).mean()) / prices
    f["dist_ma_10"] = prices / prices.rolling(10).mean() - 1
    f["dist_ma_50"] = prices / prices.rolling(50).mean() - 1
    _, betas = ff5_regression(returns, ff)
    f.update(betas)
    return {k: f[k] for k in FEATURE_NAMES}


def periodic_series(daily_index: pd.DataFrame, daily_ff: pd.DataFrame, positions: np.ndarray):
    """Sample a daily price index at ``positions`` and compound daily factor returns between them.

    Returns:
        (prices, ff) indexed by the sampled dates.
    """
    dates = daily_index.index[positions]
    prices = daily_index.iloc[positions]
    log_ff = np.log1p(daily_ff).cumsum()
    ff = np.expm1(log_ff.iloc[positions].diff())
    ff.index = dates
    return prices, ff


def rolling_weekly_features(daily_index: pd.DataFrame, daily_ff: pd.DataFrame, step: int = 5,
                            start: int = 0) -> Dict[str, pd.DataFrame]:
    """Baseline features for every trading day, each computed on the ``step``-day series ending that day.

    The daily calendar is split into ``step`` interleaved periodic series (offsets 0 .. step - 1). The weekly
    features of each series are computed with ``baseline_features`` and written back on their own days.

    Args:
        daily_index: Daily price or total-return index (dates x tickers).
        daily_ff: Daily factor returns with RF.
        step: Period length in trading days.
        start: First daily position used.

    Returns:
        Dict of daily feature frames.
    """
    T = len(daily_index)
    out = {k: pd.DataFrame(np.nan, daily_index.index, daily_index.columns) for k in FEATURE_NAMES}
    for offset in range(step):
        pos = np.arange(start + offset, T, step)
        prices, ff = periodic_series(daily_index, daily_ff, pos)
        feats = baseline_features(prices, ff)
        for k in FEATURE_NAMES:
            out[k].iloc[pos] = feats[k].to_numpy()
    return out
