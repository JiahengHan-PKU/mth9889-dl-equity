"""Decision calendars on the daily trading calendar."""
import numpy as np
import pandas as pd


def weekly_anchor_positions(dates: pd.DatetimeIndex) -> np.ndarray:
    """Positions of the last trading day of each Monday-to-Friday week (Friday, or Thursday before a holiday)."""
    week = dates.to_period("W-FRI")
    last = pd.Series(np.arange(len(dates)), index=dates).groupby(week).max()
    return last.to_numpy()


def positions_between(dates: pd.DatetimeIndex, positions: np.ndarray, start: str, end: str) -> np.ndarray:
    """Subset of ``positions`` whose dates fall in [start, end]."""
    d = dates[positions]
    return positions[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]
