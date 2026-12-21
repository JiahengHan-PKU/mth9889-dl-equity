"""Per-stock, per-day inputs of the transaction-cost model, all known at the close of each day.

half-spread  EDGE estimator of Ardia, Guidotti and Kroencke (JFE 2024) on daily open, high, low and close prices
             (the authors' ``bidask`` package), rolling over the last 63 days, halved. Corwin-Schultz (2012) and
             Abdi-Ranaldo (2017) on the same window are kept as cross-checks. Prices are split-adjusted and
             rounded to 3 decimals, so days with an adjusted close below $10 (rounding error of 0.5 bp or more)
             and missing or negative estimates are replaced by the day's cross-sectional median over the
             universe. A floor of 0.5 bp is applied.
sigma        daily volatility of total returns over the last 60 days.
adv          average daily dollar volume over the last 20 days (split-adjusted close x split-adjusted volume).
price        unadjusted close, for per-share fees.

Stock-level OHLC estimates turn out to be dominated by noise for these large caps (signed estimates of +-10 to
20 bp, 18 to 70% negative, against true half-spreads of 1 to 2 bp), so they are not used directly. Two half-spread
models are used instead, both max(half tick 0.005 / unadjusted price, a_t * sigma), spreads proportional to
volatility across stocks:
    half_spread       literature anchor: a fixed so that the 2015 universe mean equals 1.4 bp (S&P 500 effective
                      spread of 2.73 bp in 2015 TAQ data)
    half_spread_edge  stress case: a_t = previous year's pooled mean of signed yearly EDGE estimates over the
                      universe divided by the mean sigma (``spread_stock_year.csv``, no look-ahead)

Outputs in ``results/tcost/``: ``inputs.npz`` ([T, N] arrays on the alpha panel's calendar and tickers),
``half_spread_by_year.csv`` (universe medians in bp by method) and ``fig_half_spread``.

    python tcost_inputs.py
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bidask import spread
from joblib import Parallel, delayed

from eqdl.alpha import build_alpha_panel
from eqdl.data import build_dataset
from eqdl.paths import DATA_RAW, JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

OUT = JIAHENG_DIR / "results" / "tcost"
WINDOW = 63


def one_ticker(df: pd.DataFrame) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    x = df[["open", "high", "low", "adj_close"]].rename(columns={"adj_close": "close"}).reset_index(drop=True)
    out = {}
    for m in ("EDGE", "CS", "AR"):
        try:
            v = np.asarray(spread(x, width=WINDOW, method=m, sign=True), dtype=float).ravel()
            out[m] = np.concatenate([np.full(len(x) - len(v), np.nan), v])    # windows end at each row
        except Exception:
            out[m] = np.full(len(x), np.nan)
    return pd.DataFrame(out, index=df["date"].to_numpy())


def clean(raw: pd.DataFrame, bad: pd.DataFrame, uni: pd.DataFrame) -> pd.DataFrame:
    h = (raw / 2).where((raw > 0) & ~bad)
    med = h.where(uni).median(axis=1)
    return h.apply(lambda c: c.fillna(med)).clip(lower=0.5e-4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_alpha_panel()
    ds = build_dataset()
    tick, dates = p.tickers, p.dates
    raw = pd.read_parquet(DATA_RAW / "sp500_prices_with_metadata.parquet",
                          columns=["date", "ticker", "open", "high", "low", "adj_close", "close_unadj", "volume"])
    raw = raw[raw.ticker.isin(tick)].sort_values(["ticker", "date"])
    est = Parallel(n_jobs=20)(delayed(one_ticker)(g) for _, g in raw.groupby("ticker"))
    names = [t for t, _ in raw.groupby("ticker")]
    uni = pd.DataFrame(p.mask, dates, tick)
    adj = raw.pivot(index="date", columns="ticker", values="adj_close").reindex(index=dates, columns=tick)
    bad = (adj < 10) | adj.isna()
    hs = {}
    for m in ("EDGE", "CS", "AR"):
        r = pd.concat({t: e[m] for t, e in zip(names, est)}, axis=1).reindex(index=dates, columns=tick)
        hs[m] = clean(r, bad, uni)
    ret = ds.panel.total_return.reindex(index=dates, columns=tick)
    sigma = ret.rolling(60, min_periods=40).std()
    dv = (adj * raw.pivot(index="date", columns="ticker", values="volume").reindex(index=dates, columns=tick))
    adv = dv.rolling(20, min_periods=10).mean()
    price = raw.pivot(index="date", columns="ticker", values="close_unadj").reindex(index=dates, columns=tick)
    tick_half = 0.005 / price
    m15 = uni & (dates.year == 2015)[:, None]
    a_lit = 1.4e-4 / sigma.where(m15).stack().mean()
    hs_lit = np.maximum(tick_half, a_lit * sigma)
    sy = pd.read_csv(OUT / "spread_stock_year.csv")
    sig_y = sigma.where(uni).stack().groupby(level=0).mean().groupby(dates.year).mean()
    a_y = (sy.groupby("year").EDGE.mean() / 2 / sig_y).dropna()
    a_prev = pd.Series(dates.year, index=dates).map(lambda y: a_y.get(y - 1, a_y.iloc[0]))
    hs_edge = np.maximum(tick_half, sigma.mul(a_prev, axis=0))
    print("a_lit %.4f, yearly EDGE a" % a_lit, a_y.round(4).to_dict())
    np.savez_compressed(OUT / "inputs.npz", dates=np.asarray(dates, dtype="datetime64[ns]"),
                        tickers=np.asarray(tick, dtype=str), half_spread=hs_lit.to_numpy(np.float32),
                        half_spread_edge=hs_edge.to_numpy(np.float32), half_spread_edge63=hs["EDGE"].to_numpy(np.float32),
                        half_spread_cs=hs["CS"].to_numpy(np.float32), half_spread_ar=hs["AR"].to_numpy(np.float32),
                        sigma=sigma.to_numpy(np.float32), adv=adv.to_numpy(np.float32),
                        price=price.to_numpy(np.float32))
    yr = pd.DataFrame({m: (h.where(uni).median(axis=1) * 1e4).groupby(dates.year).median() for m, h in hs.items()})
    yr["model_lit"] = (hs_lit.where(uni).median(axis=1) * 1e4).groupby(dates.year).median()
    yr["model_edge"] = (hs_edge.where(uni).median(axis=1) * 1e4).groupby(dates.year).median()
    yr["sigma_bp"] = (sigma.where(uni).median(axis=1) * 1e4).groupby(dates.year).median()
    yr["adv_musd"] = (adv.where(uni).median(axis=1) / 1e6).groupby(dates.year).median()
    yr = yr.loc[2003:2015]
    yr.to_csv(OUT / "half_spread_by_year.csv")
    print(yr.round(2).to_string())
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k, m in enumerate(hs):
        s = hs[m].where(uni).median(axis=1).loc["2003":"2015"] * 1e4
        axs[0].plot(s.index, s.rolling(21).mean(), lw=1, color=CYCLE[k], label=m)
    axs[0].set_ylabel("Universe median half-spread (bp)")
    axs[0].set_title("(a) Half-spread estimators, 63-day window")
    axs[0].legend(fontsize=7, frameon=False)
    q = hs["EDGE"].where(uni).loc["2006":"2015"].stack()
    axs[1].hist(np.log10(q * 1e4), bins=50, color=CYCLE[0])
    axs[1].set_xlabel(r"$\log_{10}$ EDGE half-spread (bp), stock-days 2006-2015")
    axs[1].set_title("(b) Cross-sectional dispersion")
    save_figure(fig, JIAHENG_DIR / "figures" / "monetisation" / "fig_half_spread")


if __name__ == "__main__":
    main()
