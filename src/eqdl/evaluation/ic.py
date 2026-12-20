"""Cross-sectional rank information coefficient, vectorised over days."""
import warnings

import numpy as np
import pandas as pd


def daily_rank_ic(signal: pd.DataFrame, label: pd.DataFrame, universe: pd.DataFrame = None,
                  min_names: int = 20) -> pd.Series:
    """Spearman correlation between the signal and the label across stocks, one value per day.

    Args:
        signal: Dates x tickers scores formed at the close of each day.
        label: Dates x tickers forward returns aligned to the signal date (see ``eqdl.data.labels``).
        universe: Optional boolean membership; other names are ignored.
        min_names: Days with fewer valid names give NaN.

    Returns:
        Daily rank IC indexed by date.
    """
    s, y = signal.align(label, join="inner")
    ok = s.notna() & y.notna()
    if universe is not None:
        ok &= universe.reindex(index=s.index, columns=s.columns).fillna(False).astype(bool)
    rs = s.where(ok).rank(axis=1).to_numpy()
    ry = y.where(ok).rank(axis=1).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # days with no valid name give NaN
        rs = rs - np.nanmean(rs, axis=1, keepdims=True)
        ry = ry - np.nanmean(ry, axis=1, keepdims=True)
    num = np.nansum(rs * ry, axis=1)
    den = np.sqrt(np.nansum(rs ** 2, axis=1) * np.nansum(ry ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = num / den
    ic[ok.sum(axis=1).to_numpy() < min_names] = np.nan
    return pd.Series(ic, index=s.index, name="rank_ic")
