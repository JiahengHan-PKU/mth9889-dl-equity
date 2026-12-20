"""Readers of the three raw files in ``data/raw``."""
from pathlib import Path

import pandas as pd

from eqdl.paths import DATA_RAW

PRICES_FILE = "sp500_prices_with_metadata.parquet"
METADATA_FILE = "sp500_metadata.csv"
FF5_FILE = "FamaFrench_5_Factors_daily_returns.csv"
FF_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]


def load_prices(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Daily long-format stock panel.

    ``adj_close``, ``open``, ``high``, ``low`` and ``volume`` are split-adjusted (not dividend-adjusted).
    ``dividends`` is the cash dividend per split-adjusted share on the ex-date.

    Returns:
        Columns date, ticker, open, high, low, adj_close, close_unadj, volume, dividends.
    """
    cols = ["date", "ticker", "open", "high", "low", "adj_close", "close_unadj", "volume", "dividends"]
    df = pd.read_parquet(raw_dir / PRICES_FILE, columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_metadata(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Static ticker attributes (present-day snapshot), indexed by ticker."""
    return pd.read_csv(raw_dir / METADATA_FILE).set_index("ticker")


def load_ff5_daily(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Daily Fama-French five factors and the risk-free rate, in decimals, indexed by date."""
    ff = pd.read_csv(raw_dir / FF5_FILE)
    ff.index = pd.to_datetime(ff.pop("Date").astype(str), format="%Y%m%d")
    ff.index.name = "date"
    return ff[FF_COLS + ["RF"]] / 100.0
