"""Tests for eqdl.data: returns, rolling betas, universe and labels, with explicit no-look-ahead checks."""
import numpy as np
import pandas as pd
import pytest

from eqdl.data import (build_daily_panel, forward_residual_return, forward_total_return, pit_universe,
                       realized_residual, rolling_ff5_betas, FF_COLS)


def synthetic(T=600, N=8, seed=0, missing=0.05):
    """Factor model with known betas and some missing days."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2001-01-01", periods=T)
    f = pd.DataFrame(rng.normal(0, 0.01, (T, 5)), dates, FF_COLS)
    B = rng.normal(0.5, 0.4, (N, 5))
    y = f.to_numpy() @ B.T + 0.0002 + rng.normal(0, 0.01, (T, N))
    y[rng.random((T, N)) < missing] = np.nan
    return pd.DataFrame(y, dates, [f"S{i}" for i in range(N)]), f, B


def test_rolling_betas_match_a_direct_regression_with_missing_days():
    """The batched rolling solution equals lstsq on the same window, stock by stock."""
    y, f, _ = synthetic()
    L = rolling_ff5_betas(y, f, window=252, min_obs=126)
    t, j = 400, 3
    win = slice(t - 251, t + 1)
    yy, ff = y.iloc[win, j], f.iloc[win]
    ok = yy.notna()
    X = np.column_stack([np.ones(ok.sum()), ff[ok].to_numpy()])
    coef = np.linalg.lstsq(X, yy[ok].to_numpy(), rcond=None)[0]
    assert L.alpha.iloc[t, j] == pytest.approx(coef[0], abs=1e-10)
    assert np.allclose(L.beta[t, j], coef[1:], atol=1e-8)
    resid = yy[ok].to_numpy() - X @ coef
    assert L.resid_vol.iloc[t, j] == pytest.approx(np.sqrt(resid @ resid / (ok.sum() - 6)), rel=1e-6)


def test_rolling_betas_recover_the_true_loadings():
    """With 252 days the estimates are close to the true betas."""
    y, f, B = synthetic(T=1000, missing=0.0)
    L = rolling_ff5_betas(y, f)
    assert np.abs(L.beta[-1] - B).max() < 0.25
    assert np.isnan(L.beta[100]).all()


def test_no_look_ahead_in_betas_universe_and_realized_residual():
    """Changing everything after day t leaves betas, universe and realised residuals up to t unchanged."""
    y, f, _ = synthetic()
    dv = pd.DataFrame(np.random.default_rng(1).lognormal(10, 1, y.shape), y.index, y.columns)
    has = y.notna()
    t = 450
    y2, f2, dv2 = y.copy(), f.copy(), dv.copy()
    y2.iloc[t + 1:] = y2.iloc[t + 1:] * -3 + 0.05
    f2.iloc[t + 1:] = f2.iloc[t + 1:] * 5
    dv2.iloc[t + 1:] = dv2.iloc[t + 1:][::-1].to_numpy()
    a, b = rolling_ff5_betas(y, f), rolling_ff5_betas(y2, f2)
    assert np.allclose(a.beta[:t + 1], b.beta[:t + 1], equal_nan=True)
    assert np.allclose(realized_residual(y, f, a).iloc[:t + 1], realized_residual(y2, f2, b).iloc[:t + 1],
                       equal_nan=True)
    u1 = pit_universe(dv, has, size=4, lookback=60, min_history=60)
    u2 = pit_universe(dv2, has, size=4, lookback=60, min_history=60)
    assert u1.iloc[:t + 1].equals(u2.iloc[:t + 1])


def test_residual_label_covers_the_traded_window_with_betas_of_day_t():
    """Label of day t sums days t+2..t+6 with the betas of day t (lag 1, horizon 5)."""
    y, f, _ = synthetic(missing=0.0)
    L = rolling_ff5_betas(y, f)
    lab = forward_residual_return(y, f, L, lag=1, horizon=5)
    t, j = 300, 2
    days = range(t + 2, t + 7)
    manual = sum(y.iloc[d, j] - L.beta[t, j] @ f.iloc[d].to_numpy() for d in days)
    assert lab.iloc[t, j] == pytest.approx(manual, abs=1e-12)
    assert lab.iloc[-6:].isna().all().all() and lab.iloc[-7].notna().all()


def test_total_return_label_compounds_the_same_window():
    """Total-return label compounds days t+2..t+6."""
    r = pd.DataFrame(np.random.default_rng(2).normal(0, 0.01, (50, 3)))
    lab = forward_total_return(r, lag=1, horizon=5)
    assert lab.iloc[10, 1] == pytest.approx(np.prod(1 + r.iloc[12:17, 1]) - 1)


def test_panel_total_return_adds_dividends_and_fills_short_gaps():
    """Total return adds the dividend on the ex-date; a one-day gap gives a zero return then the catch-up."""
    dates = pd.bdate_range("2005-01-03", periods=6)
    rows = [(d, "X", 100 + i, 0.0) for i, d in enumerate(dates) if i != 3]
    df = pd.DataFrame(rows, columns=["date", "ticker", "adj_close", "dividends"])
    df.loc[df.date == dates[2], "dividends"] = 1.0
    for c in ["open", "high", "low", "close_unadj", "volume"]:
        df[c] = df["adj_close"] if c != "volume" else 1e6
    ff = pd.DataFrame(0.0, dates, FF_COLS + ["RF"])
    meta = pd.DataFrame({"sector": ["Tech"]}, index=pd.Index(["X"], name="ticker"))
    p = build_daily_panel(df, ff, meta, start="2005-01-01", end="2005-12-31")
    r = p.total_return["X"]
    assert r.iloc[2] == pytest.approx((102 + 1) / 101 - 1)
    assert r.iloc[3] == 0.0 and r.iloc[4] == pytest.approx(104 / 102 - 1)
    assert not p.has_price["X"].iloc[3]


def test_universe_has_the_requested_size_once_enough_names_qualify():
    """At most `size` names per day, exactly `size` once enough stocks have history; excluded tickers never enter."""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2001-01-01", periods=400)
    cols = [f"S{i}" for i in range(12)] + ["GOOG"]
    dv = pd.DataFrame(rng.lognormal(10, 1, (400, 13)), dates, cols)
    dv["GOOG"] *= 100
    u = pit_universe(dv, dv.notna(), size=5, lookback=100, min_history=100)
    assert u.sum(axis=1).max() == 5 and (u.iloc[150:].sum(axis=1) == 5).all()
    assert not u["GOOG"].any() and not u.iloc[:99].any().any()
