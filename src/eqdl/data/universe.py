"""Point-in-time investable universe."""
from typing import Sequence

import numpy as np
import pandas as pd

DUPLICATE_SHARE_CLASSES = ("GOOG",)  # GOOGL is kept


def pit_universe(dollar_volume: pd.DataFrame, has_price: pd.DataFrame, size: int = 100, lookback: int = 252,
                 min_history: int = 252, exclude: Sequence[str] = DUPLICATE_SHARE_CLASSES) -> pd.DataFrame:
    """Each day, the ``size`` stocks with the largest trailing mean dollar volume.

    The data have no point-in-time market capitalisation (the size bucket in the metadata is a present-day
    snapshot), so liquidity proxies size. Membership on day t uses only data up to t: a stock must trade on t and
    have at least ``min_history`` observed days before t, and it is ranked on the mean dollar volume of the last
    ``lookback`` days.

    Args:
        dollar_volume: Daily close x volume.
        has_price: True where the stock has an observation that day.
        size: Number of names.
        lookback: Trailing window of the dollar-volume mean, in trading days.
        min_history: Minimum number of observed days up to t.
        exclude: Tickers never admitted (duplicate share classes).

    Returns:
        Boolean frame, True for members.
    """
    dv = dollar_volume.where(has_price)
    trailing = dv.rolling(lookback, min_periods=lookback // 2).mean()
    history = has_price.cumsum()
    eligible = has_price & (history >= min_history) & trailing.notna()
    eligible.loc[:, eligible.columns.isin(exclude)] = False
    rank = trailing.where(eligible).rank(axis=1, ascending=False, method="first")
    return (rank <= size).fillna(False).astype(bool)
