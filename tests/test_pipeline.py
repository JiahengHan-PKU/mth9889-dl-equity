"""Checks of the ladder components: baseline features, the backtest engine and the optimiser."""
import numpy as np
import pandas as pd
import pytest

from eqdl.backtest import Trade, run_book
from eqdl.features import FEATURE_NAMES, baseline_features
from eqdl.leakage import truncation_test
from eqdl.portfolio import OptimizerConfig, optimize

FF = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]


def weekly_market(T=160, N=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2005-01-07", periods=T, freq="W-FRI")
    ff = pd.DataFrame(rng.normal(0, 0.02, (T, 5)), dates, FF)
    ff["RF"] = 0.0004
    beta = rng.normal(1, 0.3, (5, N))
    r = ff[FF].to_numpy() @ beta + 0.0004 + rng.normal(0, 0.03, (T, N))
    prices = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), dates, [f"S{i}" for i in range(N)])
    prices.iloc[:30, 0] = np.nan                                  # a late listing
    return prices, ff


def reference_features(prices, ff):
    """The baseline formulas of cells 12, 13 and 16, copied verbatim apart from loop bookkeeping."""
    returns = prices.pct_change(fill_method=None)
    f = {}
    for n in (4, 12, 26, 52):
        f[f"mom_{n}w"] = prices.pct_change(n, fill_method=None)
    f["rev_1w"] = -returns
    f["rev_2w"] = -prices.pct_change(2, fill_method=None)
    for n in (4, 12, 26):
        f[f"vol_{n}w"] = returns.rolling(n).std()
    f["vol_change"] = f["vol_4w"] / f["vol_12w"].replace(0, np.nan)
    f["ret_autocorr_12w"] = returns.rolling(12).apply(lambda x: x.autocorr() if len(x.dropna()) > 2 else np.nan,
                                                      raw=False)
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    m, s = prices.rolling(20).mean(), prices.rolling(20).std()
    f["bb_position"] = (prices - (m - 2 * s)) / ((m + 2 * s) - (m - 2 * s)).replace(0, np.nan)
    macd = prices.ewm(span=12, adjust=False).mean() - prices.ewm(span=26, adjust=False).mean()
    f["macd_signal"] = (macd - macd.ewm(span=9, adjust=False).mean()) / prices
    f["dist_ma_10"] = prices / prices.rolling(10).mean() - 1
    f["dist_ma_50"] = prices / prices.rolling(50).mean() - 1
    names = ["beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma"]
    for n in names:
        f[n] = pd.DataFrame(np.nan, prices.index, prices.columns)
    for i in range(52, len(prices)):
        win = prices.index[i - 52:i]
        for c in prices.columns:
            y = returns.loc[win, c].dropna()
            if len(y) < 26:
                continue
            X = np.column_stack([np.ones(len(y)), ff.loc[y.index, FF].to_numpy()])
            coef = np.linalg.lstsq(X, (y - ff.loc[y.index, "RF"]).to_numpy(), rcond=None)[0]
            for k, n in enumerate(names):
                f[n].iloc[i, prices.columns.get_loc(c)] = coef[k + 1]
    return f


def test_features_equal_the_baseline_formulas():
    """All 21 features match the baseline's own code (rows where the baseline's autocorr is defined)."""
    prices, ff = weekly_market()
    ours, ref = baseline_features(prices, ff), reference_features(prices, ff)
    assert list(ours) == FEATURE_NAMES
    for name in FEATURE_NAMES:
        a, b = ours[name], ref[name]
        if name == "ret_autocorr_12w":                            # baseline needs a full 12-week window
            a = a.where(prices.pct_change(fill_method=None).rolling(12).count() == 12)
        both = a.notna() & b.notna()
        assert (a.notna() == b.notna()).to_numpy().mean() > 0.99, name
        np.testing.assert_allclose(a[both], b[both], rtol=1e-6, atol=1e-9, err_msg=name)


def test_features_are_causal():
    """No feature value changes when every price and factor after the cut is scrambled."""
    prices, ff = weekly_market(T=200)
    cuts = prices.index[[80, 120, 170]]
    res = truncation_test(lambda p, f: baseline_features(p, f), {"p": prices, "f": ff}, cuts)
    assert res["passed"].all(), res


def test_engine_hand_computed_example():
    """Two stocks, one tranche, lag 1, 10 bps: NAV, turnover and cost follow the hand calculation."""
    dates = pd.bdate_range("2020-01-06", periods=5)
    R = pd.DataFrame({"A": [0, 0.10, 0.00, -0.05, 0.02], "B": [0, 0.00, 0.20, 0.10, 0.00]}, dates)
    rf = pd.Series(0.0, dates)
    dec = {0: Trade(0, pd.Series({"A": 0.5, "B": 0.5})), 2: Trade(0, pd.Series({"A": 1.0}))}
    out = run_book(R, rf, dec, lag=1, n_tranches=1, start=0, end=4, cost_bps=10)
    # Decision at day 0 executes at the close of day 1 (A's day-1 return is not earned): buy 50/50, cost 0.001.
    nav1 = 0.999
    h = np.array([0.5, 0.5]) * nav1
    h = h * np.array([1.00, 1.20])                                 # day 2
    nav2 = h.sum()
    h = h * np.array([0.95, 1.10])                                 # day 3, then the day-2 decision moves to 100% A
    pre = h.sum()
    turnover = abs(1 - h[0] / pre) + abs(0 - h[1] / pre)
    v3 = pre * (1 - 0.001 * turnover)
    nav4 = v3 * 1.02
    np.testing.assert_allclose(out.nav.to_numpy(), [1.0, nav1, nav2, v3, nav4], rtol=1e-12)
    np.testing.assert_allclose(out.trades["turnover"], [1.0, turnover], rtol=1e-12)


def test_engine_baseline_turnover_ignores_sold_names():
    """The baseline mode measures turnover on the new names only, the fixed mode on their union."""
    dates = pd.bdate_range("2020-01-06", periods=4)
    R = pd.DataFrame(0.0, dates, ["A", "B"])
    rf = pd.Series(0.0, dates)
    dec = {0: Trade(0, pd.Series({"A": 1.0})), 2: Trade(0, pd.Series({"B": 1.0}))}
    base = run_book(R, rf, dec, 0, 1, 0, 3, cost_bps=0, turnover_mode="baseline")
    fixed = run_book(R, rf, dec, 0, 1, 0, 3, cost_bps=0, turnover_mode="drifted")
    assert base.trades["turnover"].tolist() == [1.0, 1.0]
    assert fixed.trades["turnover"].tolist() == [1.0, 2.0]


def test_engine_tranches_split_capital():
    """Five tranches each start with a fifth of the capital, so one trade invests 20 percent."""
    dates = pd.bdate_range("2020-01-06", periods=3)
    R = pd.DataFrame({"A": [0.0, 0.10, 0.0]}, dates)
    out = run_book(R, pd.Series(0.0, dates), {0: Trade(0, pd.Series({"A": 1.0}))}, 0, 5, 0, 2, cost_bps=0)
    assert out.returns.iloc[0] == pytest.approx(0.02)


def random_problem(N=60, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"S{i}" for i in range(N)]
    A = rng.normal(0, 0.02, (200, N)) + rng.normal(0, 0.02, (200, 1))
    cov = pd.DataFrame(np.cov(A.T), names, names)
    mu = pd.Series(rng.normal(0.002, 0.002, N), names)
    sectors = {n: f"sec{i % 6}" for i, n in enumerate(names)}
    return mu, cov, sectors


@pytest.mark.parametrize("objective", ["max_sharpe", "target_return"])
def test_optimizer_respects_constraints(objective):
    mu, cov, sectors = random_problem()
    cfg = OptimizerConfig(max_weight=0.05, target_ret=0.002, gamma=0.1 / 52)
    w, status = optimize(objective, mu, cov, sectors, 0.0, cfg)
    assert status == "ok"
    assert w.sum() == pytest.approx(1, abs=1e-4) and w.max() <= 0.05 + 1e-4 and w.min() >= 0
    assert pd.Series(sectors).reindex(w.index).groupby(lambda a: sectors[a]).size().size > 0
    assert w.groupby(lambda a: sectors[a]).sum().max() <= 0.25 + 1e-4


def test_optimizer_failure_policies():
    """An unreachable target return gives an empty book or a minimum-variance book, as configured."""
    mu, cov, sectors = random_problem()
    cash = optimize("target_return", mu, cov, sectors, 0.0, OptimizerConfig(max_weight=0.05, target_ret=1.0))
    mv = optimize("target_return", mu, cov, sectors, 0.0,
                  OptimizerConfig(max_weight=0.05, target_ret=1.0, on_failure="min_variance"))
    assert cash[1] == "failed_cash" and cash[0].empty
    assert mv[1] == "failed_min_variance" and mv[0].sum() == pytest.approx(1, abs=1e-4)
    few = optimize("max_sharpe", mu.iloc[:10], cov, sectors, 0.0, OptimizerConfig())
    assert few[1] == "too_few_names"
