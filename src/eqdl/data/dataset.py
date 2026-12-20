"""One call that builds (or loads from cache) every daily input of the pipeline."""
import pickle
import time
from dataclasses import dataclass

import pandas as pd

from eqdl.data.betas import FactorLoadings, rolling_ff5_betas
from eqdl.data.labels import forward_residual_return, forward_total_return, realized_residual
from eqdl.data.panel import DailyPanel, build_daily_panel
from eqdl.data.raw import FF_COLS, load_ff5_daily, load_metadata, load_prices
from eqdl.data.universe import pit_universe
from eqdl.paths import DATA_PROCESSED

CACHE = DATA_PROCESSED / "daily_dataset.pkl"


@dataclass
class DailyDataset:
    """Panel, universe, rolling betas, realised residuals and the main forward labels.

    Attributes:
        panel: Prices, returns, dollar volume, factors, sectors.
        universe: Point-in-time top-100 membership.
        loadings: Rolling 252-day FF5 regressions (known at the close of each day).
        resid: Daily realised residual return with the previous day's betas.
        label_resid: Main label, residual return from the close of t + 1 to the close of t + 6.
        label_total: Compounded total return over the same window.
    """
    panel: DailyPanel
    universe: pd.DataFrame
    loadings: FactorLoadings
    resid: pd.DataFrame
    label_resid: pd.DataFrame
    label_total: pd.DataFrame
    lag: int
    horizon: int

    def labels(self, lag: int, horizon: int) -> pd.DataFrame:
        """Residual label for another lag or horizon (IC decay, holding-length studies)."""
        p = self.panel
        return forward_residual_return(p.excess_return, p.ff[FF_COLS], self.loadings, lag, horizon)


def build_dataset(lag: int = 1, horizon: int = 5, universe_size: int = 100, beta_window: int = 252,
                  use_cache: bool = True, verbose: bool = True) -> DailyDataset:
    """Build every daily input from the raw files, or load the cached result.

    Args:
        lag: Execution lag of the main label, trading days.
        horizon: Horizon of the main label, trading days.
        universe_size: Number of names in the point-in-time universe.
        beta_window: Window of the rolling FF5 regressions.
        use_cache: Reuse ``data/processed/daily_dataset.pkl`` if it was built with the same settings.
        verbose: Print timings.

    Returns:
        A ``DailyDataset``.
    """
    key = dict(lag=lag, horizon=horizon, universe_size=universe_size, beta_window=beta_window)
    if use_cache and CACHE.exists():
        with open(CACHE, "rb") as fh:
            saved_key, ds = pickle.load(fh)
        if saved_key == key:
            return ds
    t0 = time.time()
    panel = build_daily_panel(load_prices(), load_ff5_daily(), load_metadata())
    universe = pit_universe(panel.dollar_volume, panel.has_price, size=universe_size)
    loadings = rolling_ff5_betas(panel.excess_return, panel.ff[FF_COLS], window=beta_window)
    resid = realized_residual(panel.excess_return, panel.ff[FF_COLS], loadings)
    label_resid = forward_residual_return(panel.excess_return, panel.ff[FF_COLS], loadings, lag, horizon)
    label_total = forward_total_return(panel.total_return, lag, horizon)
    ds = DailyDataset(panel, universe, loadings, resid, label_resid, label_total, lag, horizon)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump((key, ds), fh, protocol=pickle.HIGHEST_PROTOCOL)
    if verbose:
        print(f"built daily dataset in {time.time() - t0:.1f}s: {panel.meta['n_dates']} days, "
              f"{panel.meta['n_tickers']} tickers")
    return ds
