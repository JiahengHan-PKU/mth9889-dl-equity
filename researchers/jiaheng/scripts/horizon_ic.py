"""IC of the adopted signal against residual returns at different horizons, with block-bootstrap standard errors.

Signal at the close of t, traded at the close of t+1 (one-day lag). Two views:
    marginal     rank IC with the residual return of the single day t+1+k, k = 1..30 (how fast the edge decays)
    cumulative   rank IC with the residual return summed over days t+2..t+1+h, h = 1..30 (the holding horizon)
Every point has a stationary block-bootstrap standard error and two-sided p-value of the daily IC series.
Signals: the adopted bagged MLP and the baseline v0. Output: results/monetisation/horizon_ic.csv, fig_horizon_ic.

    python horizon_ic.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.alpha import build_alpha_panel
from eqdl.data import build_dataset
from eqdl.evaluation import daily_rank_ic
from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style
from eqdl.stats import bootstrap_test

RES = JIAHENG_DIR / "results"
H = range(1, 31)


def point(sig, target, uni, view, h, name):
    ic = daily_rank_ic(sig, target, uni).dropna()
    r = bootstrap_test(ic.to_numpy(), "mean", n_boot=2000, seed=h)
    return {"signal": name, "view": view, "h": h, "ic": ic.mean(), "se": r.se, "p": r.p_value, "days": len(ic)}


def main():
    p = build_alpha_panel()
    ds = build_dataset()
    sig = pd.read_parquet(RES / "signals" / "dl_bag_w8.parquet")
    v0 = pd.DataFrame(np.load(RES / "dl" / "scores_v0.npy"), p.dates, p.tickers).reindex(index=sig.index)
    resid = ds.resid.reindex(columns=sig.columns)
    uni = ds.universe.reindex(index=sig.index, columns=sig.columns).fillna(False).astype(bool)
    csum = resid.fillna(0).cumsum()
    jobs = []
    for name, s in (("Bagged MLP", sig), ("v0 baseline", v0)):
        for h in H:
            marg = resid.shift(-(1 + h))
            cum = (csum.shift(-(1 + h)) - csum.shift(-1)).where(resid.shift(-(1 + h)).notna())
            jobs += [(s, marg, "marginal", h, name), (s, cum, "cumulative", h, name)]
    rows = Parallel(n_jobs=20)(delayed(point)(s, t.reindex(index=sig.index), uni, v, h, n) for s, t, v, h, n in jobs)
    df = pd.DataFrame(rows)
    (RES / "monetisation").mkdir(exist_ok=True)
    df.to_csv(RES / "monetisation" / "horizon_ic.csv", index=False)
    print(df[df.signal == "Bagged MLP"].pivot(index="h", columns="view", values=["ic", "p"]).round(4).to_string())
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for ax, view, title in ((axs[0], "marginal", "(a) Residual return of day t+1+k only"),
                            (axs[1], "cumulative", "(b) Residual return of days t+2 to t+1+h")):
        for k, name in enumerate(("Bagged MLP", "v0 baseline")):
            d = df[(df.signal == name) & (df.view == view)]
            ax.errorbar(d.h + (k - 0.5) * 0.25, d.ic * 100, yerr=1.96 * d.se * 100, fmt="o-", ms=2.5, lw=0.9,
                        capsize=1.5, color=CYCLE[k], label=name)
            sig5 = d[d.p < 0.05]
            ax.scatter(sig5.h + (k - 0.5) * 0.25, sig5.ic * 100, s=14, facecolors="none", edgecolors="k", lw=0.6,
                       zorder=5)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(title)
    axs[0].set_xlabel("Day k after the trade")
    axs[1].set_xlabel("Holding horizon h (days)")
    axs[0].set_ylabel("Mean daily rank IC (%)")
    axs[0].legend(fontsize=7, frameon=False)
    save_figure(fig, JIAHENG_DIR / "figures" / "monetisation" / "fig_horizon_ic")


if __name__ == "__main__":
    main()
