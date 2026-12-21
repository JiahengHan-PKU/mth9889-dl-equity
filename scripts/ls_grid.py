"""Rolling market-neutral long-short books from the adopted signal, with the transaction cost split into components.

Construction (no optimiser, so only the rolling scheme changes across cells). Each day t the signal (optionally
smoothed by an EMA of half-life ``hl`` days) is ranked within the universe, the centred ranks are residualised by
a cross-sectional regression on a constant, the market beta and sector dummies (dollar, beta and sector neutral),
and scaled to gross exposure 2 (100/100). The book held from the close of t+1 is the average of the last ``L``
daily targets (L tranches). It earns the next day's total returns. Trades are the daily change of the book.

Costs per day, as fractions of capital (AUM), for a trade of size d_i (fraction of AUM) in stock i:
    spread   |d_i| * half-spread_i              (tcost_inputs.py, literature-anchored model unless --spread edge)
    fees     sells: |d_i| * SEC Section 31 rate + |d_i| / price_i * FINRA TAF per share; all trades: commission
             ``--commission-bp``; shorts: borrow fee ``--borrow-bp`` per year on the short side
    impact   Y * sigma_i * |d_i| * sqrt(|d_i| * AUM / ADV_i)   (square-root law, Y = ``--impact-y``)
Sharpe ratios and annualised means come with stationary block-bootstrap 95% intervals of the daily series.

Outputs: results/monetisation/ls_grid<tag>.csv and, for the main run, fig_ls_grid.

    python ls_grid.py                              # grid over L and hl at AUM $10M
    python ls_grid.py --capacity --L 5 --hl 2      # AUM sweep $1M..$1B, Y in {0.5, 1, 1.5}, both spread models
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.alpha import build_alpha_panel
from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style
from eqdl.stats import bootstrap_test

RES = JIAHENG_DIR / "results"
LS, HLS = [1, 2, 3, 5, 7, 10, 15], [0, 1, 2, 3, 5]
FALLBACK_FEES = {"sec31": 20.0e-6, "taf": 0.0001}           # used only if results/tcost/fee_schedule.csv is absent


def fee_series(dates: pd.DatetimeIndex):
    f = RES / "tcost" / "fee_schedule.csv"
    if not f.exists():
        return pd.Series(FALLBACK_FEES["sec31"], dates), pd.Series(FALLBACK_FEES["taf"], dates)
    t = pd.read_csv(f, parse_dates=["effective_date"])
    out = []
    for key in ("sec", "taf"):
        r = t[t.fee.str.lower().str.contains(key)].sort_values("effective_date")
        rate = r.rate.astype(float).to_numpy()
        if key == "sec":
            rate = rate / 1e6 if np.nanmedian(rate) > 1 else rate          # dollars per million -> fraction
        s = pd.Series(rate, r.effective_date.to_numpy()).reindex(dates.union(r.effective_date)).ffill().reindex(dates)
        out.append(s.bfill())
    return out[0], out[1]


def load():
    p = build_alpha_panel()
    ds = build_dataset()
    sig = pd.read_parquet(RES / "signals" / "dl_bag_w8.parquet")
    dates, tick = sig.index, sig.columns
    z = np.load(RES / "tcost" / "inputs.npz")
    zi = pd.DatetimeIndex(z["dates"]).get_indexer(dates)
    ti = pd.Index(z["tickers"]).get_indexer(tick)
    inp = {k: pd.DataFrame(z[k][zi][:, ti], dates, tick) for k in
           ("half_spread", "half_spread_edge", "sigma", "adv", "price")}
    uni = ds.universe.reindex(index=dates, columns=tick).fillna(False).astype(bool)
    ret = ds.panel.total_return.reindex(columns=tick)
    li = ds.loadings.tickers.get_indexer(tick)
    di = ds.loadings.dates.get_indexer(dates)
    beta = pd.DataFrame(ds.loadings.beta[di][:, li, 0], dates, tick)
    sector = ds.panel.sector.reindex(tick).fillna("Unknown")
    sec31, taf = fee_series(dates)
    return dict(sig=sig, uni=uni, ret=ret, beta=beta, sector=sector, sec31=sec31, taf=taf, **inp)


def targets(sig, uni, beta, sector):
    """Dollar-, beta- and sector-neutral rank weights with gross exposure 2."""
    D = pd.get_dummies(sector).astype(float)
    out = np.zeros(sig.shape)
    S, U, B = sig.to_numpy(), uni.to_numpy(), beta.to_numpy()
    for t in range(len(sig)):
        m = U[t] & np.isfinite(S[t]) & np.isfinite(B[t])
        if m.sum() < 20:
            continue
        r = pd.Series(S[t][m]).rank().to_numpy()
        r = r - r.mean()
        X = np.column_stack([np.ones(m.sum()), B[t][m], D.to_numpy()[m]])
        e = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
        out[t, m] = 2 * e / np.abs(e).sum()
    return pd.DataFrame(out, sig.index, sig.columns)


def book_costs(T, d, L, aum, y_imp, spread, commission_bp, borrow_bp):
    """Daily gross PnL and cost components (fractions of AUM) of the L-tranche book of targets T."""
    book = T.rolling(L, min_periods=1).mean().shift(1).fillna(0.0)        # target of t held from the close of t+1
    ret = d["ret"].reindex(index=book.index).fillna(0.0)
    gross = (book.shift(1) * ret).sum(1)
    trade = book.diff().fillna(book)
    a = trade.abs()
    hs = d["half_spread_edge" if spread == "edge" else "half_spread"].fillna(d["half_spread"].median().median())
    spread_c = (a * hs).sum(1)
    sells = a.where(trade < 0, 0.0)
    fees = (sells.sum(1) * d["sec31"] + (sells / d["price"]).sum(1) * d["taf"] + a.sum(1) * commission_bp / 1e4
            + book.clip(upper=0).abs().sum(1) * borrow_bp / 1e4 / 252)
    adv = d["adv"].where(d["adv"] > 0)
    impact = (y_imp * d["sigma"] * a * np.sqrt(a * aum / adv)).sum(1)
    out = pd.DataFrame({"gross": gross, "spread": spread_c, "fees": fees, "impact": impact.fillna(0.0),
                        "turnover": a.sum(1)})
    out["net"] = out.gross - out.spread - out.fees - out.impact
    return out.iloc[25:]


def summarise(daily: pd.DataFrame, **keys):
    row = dict(keys)
    for c in ("gross", "net"):
        x = daily[c].to_numpy()
        r = bootstrap_test(x, "sharpe", n_boot=1000, seed=0, periods_per_year=252)
        row[f"sharpe_{c}"], row[f"sharpe_{c}_lo"], row[f"sharpe_{c}_hi"] = r.estimate, r.ci[0], r.ci[1]
    for c in ("gross", "spread", "fees", "impact", "net"):
        x = daily[c].to_numpy()
        r = bootstrap_test(x, "mean", n_boot=1000, seed=1)
        row[f"ann_{c}"], row[f"ann_{c}_lo"], row[f"ann_{c}_hi"] = 252 * r.estimate, 252 * r.ci[0], 252 * r.ci[1]
    row["vol"] = daily.gross.std() * np.sqrt(252)
    row["turnover_per_year"] = daily.turnover.mean() * 252
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aum", type=float, default=1e7)
    ap.add_argument("--impact-y", type=float, default=1.0)
    ap.add_argument("--spread", default="lit", choices=["lit", "edge"])
    ap.add_argument("--commission-bp", type=float, default=0.5)
    ap.add_argument("--borrow-bp", type=float, default=50.0)
    ap.add_argument("--capacity", action="store_true")
    ap.add_argument("--L", type=int, default=5)
    ap.add_argument("--hl", type=int, default=2)
    args = ap.parse_args()
    d = load()
    out = RES / "monetisation"
    hls = [args.hl] if args.capacity else HLS
    T = {hl: targets(d["sig"] if hl == 0 else d["sig"].ewm(halflife=hl, min_periods=1).mean(), d["uni"], d["beta"],
                     d["sector"]) for hl in hls}
    if args.capacity:
        cells = [(args.L, args.hl, aum, y, sp) for aum in (1e6, 5e6, 1e7, 5e7, 1e8, 5e8, 1e9)
                 for y in (0.5, 1.0, 1.5) for sp in ("lit", "edge")]
        tag = f"_capacity_L{args.L}_hl{args.hl}"
    else:
        cells = [(L, hl, args.aum, args.impact_y, args.spread) for L in LS for hl in hls]
        tag = ""

    def run(L, hl, aum, y, sp):
        daily = book_costs(T[hl], d, L, aum, y, sp, args.commission_bp, args.borrow_bp)
        return summarise(daily, L=L, hl=hl, aum=aum, impact_y=y, spread=sp)
    rows = Parallel(n_jobs=20)(delayed(run)(*c) for c in cells)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"ls_grid{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    show = ["L", "hl", "aum", "impact_y", "spread", "sharpe_gross", "sharpe_net", "ann_gross", "ann_spread", "ann_fees",
            "ann_impact", "ann_net", "turnover_per_year"]
    print(df[show].round(4).to_string(index=False))
    if not args.capacity:
        plot_grid(df)


def plot_grid(df):
    set_style()
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for k, hl in enumerate(sorted(df.hl.unique())):
        g = df[df.hl == hl].sort_values("L")
        x = np.arange(len(g)) + (k - 2) * 0.08
        axs[0].errorbar(x, g.sharpe_gross, yerr=[g.sharpe_gross - g.sharpe_gross_lo, g.sharpe_gross_hi - g.sharpe_gross],
                        fmt="o-", ms=2.5, lw=0.9, capsize=1.5, color=CYCLE[k], label=f"half-life {hl}")
        axs[2].errorbar(x, g.sharpe_net, yerr=[g.sharpe_net - g.sharpe_net_lo, g.sharpe_net_hi - g.sharpe_net],
                        fmt="o-", ms=2.5, lw=0.9, capsize=1.5, color=CYCLE[k])
    g = df[df.hl == 0].sort_values("L")
    x = np.arange(len(g))
    bottom = np.zeros(len(g))
    for c, col in (("spread", CYCLE[0]), ("fees", CYCLE[1]), ("impact", CYCLE[2])):
        axs[1].bar(x, g[f"ann_{c}"] * 100, 0.6, bottom=bottom, color=col, label=c)
        bottom += g[f"ann_{c}"].to_numpy() * 100
    axs[1].plot(x, g.ann_gross * 100, "o-", color="k", ms=3, lw=0.9, label="gross return")
    for ax in axs:
        ax.set_xticks(np.arange(len(g)), g.L)
        ax.set_xlabel("Tranches L (holding days)")
    axs[0].set_ylabel("Sharpe ratio")
    axs[0].set_title("(a) Gross Sharpe")
    axs[0].legend(fontsize=6, frameon=False)
    axs[1].set_ylabel("% per year")
    axs[1].set_title("(b) Costs, no smoothing, AUM $10M")
    axs[1].legend(fontsize=6, frameon=False)
    axs[2].axhline(0, color="k", lw=0.6)
    axs[2].set_title("(c) Net Sharpe")
    save_figure(fig, JIAHENG_DIR / "figures" / "monetisation" / "fig_ls_grid")


if __name__ == "__main__":
    main()
