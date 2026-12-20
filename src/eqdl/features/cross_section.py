"""Cross-sectional transforms applied on each date."""
from typing import Optional

import numpy as np
import pandas as pd


def cs_zscore(df: pd.DataFrame, mask: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Z-score each row across stocks (population std, as in the baseline). Rows with fewer than 2 values are NaN.

    Args:
        df: Dates x tickers.
        mask: Optional boolean membership; values outside it are set to NaN before standardising.
    """
    x = df if mask is None else df.where(mask.reindex(index=df.index, columns=df.columns).fillna(False).astype(bool))
    mean = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0)
    z = x.sub(mean, axis=0).div(sd.replace(0, np.nan), axis=0)
    z[x.count(axis=1) < 2] = np.nan
    return z
