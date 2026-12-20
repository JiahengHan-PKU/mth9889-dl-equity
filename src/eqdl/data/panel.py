"""Wide daily panels on the trading calendar: prices, total returns, dollar volume, factor returns."""
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

from eqdl.data.raw import FF_COLS

FFILL_LIMIT = 5


@dataclass
class DailyPanel:
    """All daily inputs, wide format (dates x tickers), aligned on one trading calendar.

    Attributes:
        prices: Wide frames 'open', 'high', 'low', 'close' (split-adjusted adj_close), 'close_unadj', 'volume',
            'dividends'. Prices are forward-filled for at most ``FFILL_LIMIT`` days.
        has_price: True where the raw file has an observation on that day.
        total_return: (close_t + dividend_t) / close_{t-1} - 1 on the forward-filled close.
        dollar_volume: close x volume (both split-adjusted, so the split factors cancel).
        ff: Daily Mkt-RF, SMB, HML, RMW, CMA and RF in decimals.
        sector: Static sector label per ticker (present-day snapshot, used only for constraints).
    """
    prices: Dict[str, pd.DataFrame]
    has_price: pd.DataFrame
    total_return: pd.DataFrame
    dollar_volume: pd.DataFrame
    ff: pd.DataFrame
    sector: pd.Series
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.total_return.index

    @property
    def tickers(self) -> pd.Index:
        return self.total_return.columns

    @property
    def excess_return(self) -> pd.DataFrame:
        """Total return minus the daily risk-free rate."""
        return self.total_return.sub(self.ff["RF"], axis=0)


def build_daily_panel(prices: pd.DataFrame, ff: pd.DataFrame, metadata: pd.DataFrame, start: str = "1998-01-01",
                      end: str = "2020-11-24") -> DailyPanel:
    """Pivot the long price file to wide panels on the Fama-French trading calendar.

    The calendar is the set of dates in the factor file between ``start`` and the last price date (capped at
    ``end``), so weekends and exchange holidays are excluded. A missing price is forward-filled for at most
    ``FFILL_LIMIT`` trading days: the return is 0 on the filled days and the catch-up move lands on the day the
    price reappears. Longer gaps stay NaN.

    Args:
        prices: Output of ``load_prices``.
        ff: Output of ``load_ff5_daily``.
        metadata: Output of ``load_metadata``.
        start: First calendar date (1998 gives one year of warm-up before 2000).
        end: Last calendar date.

    Returns:
        A ``DailyPanel``.
    """
    last = min(pd.Timestamp(end), prices["date"].max())
    dates = ff.index[(ff.index >= pd.Timestamp(start)) & (ff.index <= last)]
    wide = {c: prices.pivot(index="date", columns="ticker", values=c).reindex(dates)
            for c in ["open", "high", "low", "adj_close", "close_unadj", "volume", "dividends"]}
    has_price = wide["adj_close"].notna()
    out = {"close": wide["adj_close"].ffill(limit=FFILL_LIMIT)}
    for c in ["open", "high", "low", "close_unadj"]:
        out[c] = wide[c].ffill(limit=FFILL_LIMIT)
    out["volume"] = wide["volume"]
    out["dividends"] = wide["dividends"].fillna(0.0)
    close = out["close"]
    total_return = (close + out["dividends"]) / close.shift(1) - 1.0
    dollar_volume = close * out["volume"]
    sector = metadata["sector"].reindex(close.columns).fillna("Unknown")
    meta = {"start": dates[0], "end": dates[-1], "n_dates": len(dates), "n_tickers": close.shape[1],
            "ffill_limit": FFILL_LIMIT, "filled_cells": int((close.notna() & ~has_price).to_numpy().sum())}
    return DailyPanel(out, has_price, total_return, dollar_volume, ff.loc[dates, FF_COLS + ["RF"]], sector, meta)
