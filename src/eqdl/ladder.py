"""The bug-fix ladder: the instructor's pipeline with one defect fixed per rung.

A rung is a set of switches. ``run_rung`` builds the decision calendar, the 21 baseline features, the training
target, walk-forward ML scores (cached by the switches that affect them), expected returns, covariances, the three
optimised books and their daily accounting, and returns everything needed for the IC and PnL comparisons.
"""
import os
import pickle
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.backtest import Trade, run_book, weekly_anchor_positions
from eqdl.data import FF_COLS, DailyDataset, build_dataset, rolling_ff5_betas
from eqdl.evaluation import daily_rank_ic
from eqdl.features import FEATURE_NAMES, baseline_features, cs_zscore, periodic_series, rolling_weekly_features
from eqdl.models import walk_forward
from eqdl.portfolio import OBJECTIVES, OptimizerConfig, baseline_cov, ledoit_wolf_cov, optimize
from eqdl.portfolio import return_unit_mu, zscore_mu

HOLD = 5                      # trading days per holding period (one week)
PERIODS = 52                  # holding periods per year


@dataclass(frozen=True)
class Rung:
    """Switches of one ladder rung. Defaults are the instructor's baseline."""
    name: str = "R0 baseline"
    universe: str = "baseline403"     # or 'pit100'
    returns: str = "price"            # or 'total'
    target: str = "ff5_alpha"         # or 'fwd_resid'
    cov: str = "baseline"             # or 'ledoit_wolf'
    mu: str = "zscore"                # or 'return_units'
    gamma: float = 0.1                # 0.1 / 52 after the fix
    turnover: str = "baseline"        # or 'drifted'
    on_failure: str = "cash"          # or 'min_variance'
    lag: int = 0                      # execution lag in trading days
    book: str = "weekly"              # or 'rolling5'

    @property
    def signal_key(self) -> str:
        return f"{self.universe}-{self.returns}-{self.target}-lag{self.lag}-{self.book}"


def ladder() -> List[Rung]:
    """Rungs 0 to 9, each changing one thing with respect to the previous one."""
    r = [Rung()]
    steps = [("R1 PIT top-100 universe", dict(universe="pit100")),
             ("R2 total returns", dict(returns="total")),
             ("R3 forward residual target", dict(target="fwd_resid")),
             ("R4 Ledoit-Wolf covariance", dict(cov="ledoit_wolf")),
             ("R5 return-unit mu and gamma", dict(mu="return_units", gamma=0.1 / 52)),
             ("R6 drifted-weight turnover", dict(turnover="drifted")),
             ("R7 min-variance fallback", dict(on_failure="min_variance")),
             ("R8 one-day execution lag", dict(lag=1)),
             ("R9 daily rolling book", dict(book="rolling5"))]
    for name, change in steps:
        r.append(replace(r[-1], name=name, **change))
    return r


class Context:
    """Shared inputs of all rungs (built once, kept in memory)."""

    def __init__(self, ds: Optional[DailyDataset] = None, first_date: str = "2000-01-01"):
        self.ds = ds or build_dataset()
        p = self.ds.panel
        self.dates = p.dates
        self.close = p.prices["close"]
        self.tri = (1 + p.total_return.fillna(0)).cumprod().where(self.close.notna())
        self.price_ret = self.close.pct_change(fill_method=None)
        self.ff = p.ff
        self.sector = p.sector.to_dict()
        window = self.close.loc[first_date:]
        keep = window.notna().sum() >= int(0.8 * len(window))
        self.static403 = keep[keep].index                        # baseline cell 8 (uses the whole sample)
        anchors = weekly_anchor_positions(self.dates)
        self.anchors = anchors[self.dates[anchors] >= pd.Timestamp(first_date)]
        self.first_pos = int(self.dates.searchsorted(pd.Timestamp(first_date)))
        ex = p.total_return.sub(p.ff["RF"], axis=0)
        self.cum_ex = ex.fillna(0).cumsum().to_numpy()
        self.cum_nan = ex.isna().cumsum().to_numpy()
        self.cum_f = p.ff[FF_COLS].cumsum().to_numpy()
        self.beta = self.ds.loadings.beta
        self.beta_mkt = self.ds.loadings.beta_frame(0)
        self.resid_vol = self.ds.loadings.resid_vol
        self.rf5 = p.ff["RF"].rolling(HOLD).sum()

    def index(self, returns: str) -> pd.DataFrame:
        return self.close if returns == "price" else self.tri

    def daily_returns(self, returns: str) -> pd.DataFrame:
        return self.price_ret if returns == "price" else self.ds.panel.total_return

    def window_residual(self, beta_pos: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """FF5 residual summed over days start+1..end with the betas of day beta_pos, one row per triple."""
        T = len(self.dates)
        ok = end < T
        s, e = start[ok], end[ok]
        out = np.full((len(start), self.cum_ex.shape[1]), np.nan)
        ex = self.cum_ex[e] - self.cum_ex[s]
        f = self.cum_f[e] - self.cum_f[s]
        res = ex - np.einsum("rnk,rk->rn", self.beta[beta_pos[ok]], f)
        res[(self.cum_nan[e] - self.cum_nan[s]) > 0] = np.nan
        out[ok] = res
        return out


def _rows_mask(ctx: Context, rung: Rung, pos: np.ndarray) -> pd.DataFrame:
    """Usable stocks per decision row: the universe and a price on that day."""
    dates = ctx.dates[pos]
    has = ctx.close.iloc[pos].notna()
    if rung.universe == "baseline403":
        m = pd.DataFrame(False, dates, ctx.close.columns)
        m[ctx.static403] = True
        return m & has.to_numpy()
    return ctx.ds.universe.iloc[pos].set_axis(dates) & has.to_numpy()


def decision_positions(ctx: Context, rung: Rung) -> np.ndarray:
    """Daily positions of the decision rows: weekly anchors, or every day from the first date."""
    return ctx.anchors if rung.book == "weekly" else np.arange(ctx.first_pos, len(ctx.dates))


def build_signal(ctx: Context, rung: Rung, start: str, end: str, n_jobs: Optional[int] = None) -> Dict:
    """Features, target, walk-forward scores and the evaluation label on the decision rows of [start, end]."""
    pos = decision_positions(ctx, rung)
    dates = ctx.dates[pos]
    idx = ctx.index(rung.returns)
    if rung.book == "weekly":
        prices, ff = periodic_series(idx, ctx.ff, pos)
        feats = baseline_features(prices, ff)
        period_ret = prices.pct_change(fill_method=None)
        window, every = 104, 1
    else:
        daily = rolling_weekly_features(idx, ctx.ff, step=HOLD, start=ctx.first_pos)
        feats = {k: v.iloc[pos] for k, v in daily.items()}
        window, every = 520, HOLD
    mask = _rows_mask(ctx, rung, pos)
    feats = {k: cs_zscore(v, mask) for k, v in feats.items()}
    n = len(pos)
    # evaluation label: residual return over the window actually traded
    exec_pos = pos + rung.lag
    if rung.book == "weekly":
        exit_pos = np.append(pos[1:], len(ctx.dates) + 10) + rung.lag
    else:
        exit_pos = exec_pos + HOLD
    eval_label = pd.DataFrame(ctx.window_residual(pos, exec_pos, exit_pos), dates, ctx.close.columns)
    known_row = np.searchsorted(pos, exit_pos)              # first row by whose close the label is known
    if rung.target == "ff5_alpha":
        ex = period_ret.sub(ff["RF"], axis=0)
        alpha = rolling_ff5_betas(ex, ff[FF_COLS], window=52, min_obs=26).alpha
        alpha.iloc[:51] = np.nan
        target = alpha
        label_end = np.arange(n)
    else:
        target = eval_label
        label_end = known_row
    target_z = cs_zscore(target, mask)
    rows = np.flatnonzero((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)))
    scores = walk_forward(feats, target_z, mask, label_end, rows, window, every, n_jobs=n_jobs)
    return {"pos": pos, "dates": dates, "rows": rows, "scores": scores, "eval_label": eval_label, "mask": mask,
            "period_ret": period_ret if rung.book == "weekly" else None}


def _period_cov(ctx: Context, rung: Rung, sig: Dict, r: int, names: pd.Index) -> pd.DataFrame:
    if rung.book == "weekly":
        hist = sig["period_ret"].iloc[max(0, r - 51):r + 1]
    else:
        p = sig["pos"][r]
        back = p - HOLD * np.arange(52)[::-1]
        back = back[back - HOLD >= 0]
        idx = ctx.index(rung.returns)
        hist = pd.DataFrame(idx.iloc[back].to_numpy() / idx.iloc[back - HOLD].to_numpy() - 1, idx.index[back],
                            idx.columns)
    hist = hist[names] if rung.universe == "pit100" else hist
    return baseline_cov(hist) if rung.cov == "baseline" else ledoit_wolf_cov(hist)


def _row_inputs(ctx: Context, rung: Rung, sig: Dict, r: int):
    """Expected returns, covariance and risk-free rate of one decision row (built in the main process)."""
    p = sig["pos"][r]
    score = sig["scores"].iloc[r].dropna()
    names = sig["mask"].iloc[r]
    names = names[names].index
    cov = _period_cov(ctx, rung, sig, r, names)
    rf = float(ctx.rf5.iloc[p]) if np.isfinite(ctx.rf5.iloc[p]) else 0.0
    if rung.mu == "zscore":
        mu = zscore_mu(score)
    else:
        mu = return_unit_mu(score, ctx.beta_mkt.iloc[p], ctx.resid_vol.iloc[p] * np.sqrt(HOLD), rf, PERIODS)
    return mu, cov, rf


def _solve(mu: pd.Series, cov: pd.DataFrame, rf: float, sectors: Dict[str, str], cfg: OptimizerConfig):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _solve_body(mu, cov, rf, sectors, cfg)


def _solve_body(mu: pd.Series, cov: pd.DataFrame, rf: float, sectors: Dict[str, str], cfg: OptimizerConfig):
    if cov.empty or len(mu) == 0:
        return {o: (pd.Series(dtype=float), "no_input") for o in OBJECTIVES}
    return {o: optimize(o, mu, cov, sectors, rf, cfg) for o in OBJECTIVES}


def run_rung(ctx: Context, rung: Rung, start: str, end: str, cache_dir: Optional[Path] = None,
             n_jobs: Optional[int] = None, scores_override: Optional[pd.DataFrame] = None) -> Dict:
    """Run one rung on decision dates in [start, end].

    ``scores_override`` (dates x tickers) replaces the rung's own walk-forward scores, so an external alpha can be
    run through exactly the same expected-return, risk, optimiser and engine settings.

    Returns:
        Dict with the rung, IC series, scores, per-objective ``BookResult`` and optimiser statuses.
    """
    n_jobs = n_jobs or os.cpu_count() or 4
    sig = None
    if cache_dir is not None:
        f = Path(cache_dir) / f"signal_{rung.signal_key}_{start}_{end}.pkl"
        if f.exists():
            sig = pickle.load(open(f, "rb"))
    if sig is None:
        sig = build_signal(ctx, rung, start, end, n_jobs)
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            pickle.dump(sig, open(f, "wb"))
    if scores_override is not None:
        sig = dict(sig, scores=scores_override.reindex(index=sig["dates"], columns=sig["scores"].columns))
    rows = sig["rows"]
    rows = rows[sig["scores"].iloc[rows].notna().any(axis=1).to_numpy()]
    cfg = OptimizerConfig(gamma=rung.gamma, on_failure=rung.on_failure)
    inputs = [_row_inputs(ctx, rung, sig, int(r)) for r in rows]
    sectors = {a: ctx.sector.get(a, "Unknown") for a in ctx.close.columns}
    sols = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(_solve)(mu, cov, rf, sectors, cfg) for mu, cov, rf in inputs)
    k = 1 if rung.book == "weekly" else HOLD
    books, status = {}, {}
    last = min(len(ctx.dates) - 1, int(sig["pos"][rows[-1]]) + rung.lag + HOLD)
    if rung.book == "weekly" and rows[-1] + 1 < len(sig["pos"]):
        last = min(len(ctx.dates) - 1, int(sig["pos"][rows[-1] + 1]) + rung.lag)
    for o in OBJECTIVES:
        decisions = {int(sig["pos"][r]): Trade(i % k, s[o][0], s[o][1]) for i, (r, s) in enumerate(zip(rows, sols))}
        books[o] = run_book(ctx.daily_returns(rung.returns), ctx.ff["RF"], decisions, rung.lag, k,
                            int(sig["pos"][rows[0]]), last, turnover_mode=rung.turnover,
                            cash_earns_rf=rung.on_failure != "cash")
        status[o] = pd.Series([s[o][1] for s in sols]).value_counts()
    scores = sig["scores"].iloc[rows]
    ic = daily_rank_ic(scores, sig["eval_label"].iloc[rows], sig["mask"].iloc[rows])
    return {"rung": asdict(rung), "ic": ic, "scores": scores, "books": books, "status": status}
