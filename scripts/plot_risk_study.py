"""Figures of the covariance study (development period 2006-2015).

risk_gmv_vol       realised volatility of the capped long-only GMV and of the unconstrained GMV per estimator,
                   with 95% stationary-bootstrap intervals (top), and the paired change in realised variance
                   against NLS with its 95% paired-bootstrap interval and p-value (bottom)
risk_bias_time     one-year rolling bias statistic (realised over predicted variance) of the capped GMV and of
                   random long-only portfolios

Usage: python plot_risk_study.py [--tag TAG]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import style
from eqdl.stats import paired_bootstrap_test

LABEL = {"baseline": "Baseline (weekly)", "sample": "Sample (daily)", "lw": "Ledoit-Wolf", "nls": "NLS",
         "det": "Det denoiser", "diffusion": "Diffusion", "e2e_gmv": "E2E GMV", "ipca": "IPCA"}
SHOWN = ["baseline", "lw", "nls", "diffusion", "ipca"]          # series in the time plot (others behave like NLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    res = JIAHENG_DIR / "results" / "risk" / args.tag
    fig_dir = JIAHENG_DIR / "figures" / "overnight"
    fig_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    summ = pd.read_csv(res / "risk_summary.csv", index_col=0)
    df = pd.read_parquet(res / "risk_study.parquet")
    style.set_style()
    order = [e for e in LABEL if e in summ.index]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), sharey=True)
    y = np.arange(len(order))[::-1]
    piv = {t: df.pivot(index="date", columns="estimator", values=f"rv_{t}") for t in ("gmv", "ugmv")}
    titles = {"gmv": "Long-only GMV, 2% name and 25% sector caps", "ugmv": "Unconstrained GMV"}
    for c, tag in enumerate(("gmv", "ugmv")):
        ax = axes[0, c]
        v = 100 * summ.loc[order, f"vol_{tag}"].to_numpy()
        lo = 100 * summ.loc[order, f"vol_{tag}_lo"].to_numpy()
        hi = 100 * summ.loc[order, f"vol_{tag}_hi"].to_numpy()
        ax.axvline(100 * summ.loc["nls", f"vol_{tag}"], color=style.PALETTE["grey"], lw=0.8, ls="--", zorder=1)
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", ms=4, color=style.PALETTE["blue"], ecolor="0.35",
                    elinewidth=1.0, capsize=2, zorder=3)
        ax.set_title(f"({'ab'[c]}) {titles[tag]}", fontsize=9)
        ax.set_xlabel("Realised volatility, % per year")
        ax.grid(axis="y", visible=False)
        # paired differences against NLS: relative change in mean realised variance with a paired 95% interval
        ax = axes[1, c]
        ref = piv[tag]["nls"]
        for k, e in enumerate(order):
            if e == "nls":
                continue
            r = paired_bootstrap_test(piv[tag][e], ref, "mean", n_boot=10000, seed=0)
            m = ref.mean()
            est, lo_, hi_ = 100 * r.estimate / m, 100 * r.ci[0] / m, 100 * r.ci[1] / m
            ax.errorbar([est], [y[k]], xerr=[[est - lo_], [hi_ - est]], fmt="o", ms=4, capsize=2, elinewidth=1.0,
                        color=style.PALETTE["blue"], ecolor="0.35", zorder=3)
            ax.annotate(f"p={r.p_value:.3f}", (hi_, y[k]), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7, color="0.25")
        ax.axvline(0, color=style.PALETTE["grey"], lw=0.8, ls="--", zorder=1)
        ax.set_title(f"({'cd'[c]}) Change in realised variance vs NLS", fontsize=9)
        ax.set_xlabel("% of NLS realised variance")
        ax.grid(axis="y", visible=False)
        xl = ax.get_xlim()
        ax.set_xlim(xl[0], xl[1] + 0.25 * (xl[1] - xl[0]))
    for r in range(2):
        axes[r, 0].set_yticks(y, [LABEL[e] for e in order])
    style.save_figure(fig, fig_dir / f"risk_gmv_vol{suffix}")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    for ax, col, title in zip(axes, ("bias_gmv", "bias_rand_pooled"),
                              ("(a) Long-only capped GMV", "(b) Random long-only portfolios (100 Dirichlet draws per date)")):
        for i, e in enumerate(SHOWN):
            d = df[df.estimator == e].set_index("date").sort_index()
            if col == "bias_gmv":                              # pooled over a trailing year: sum realised / sum predicted
                b = d["rv_gmv"].rolling(50, min_periods=25).sum() / d["pred_gmv"].rolling(50, min_periods=25).sum()
            else:
                b = d[col].rolling(50, min_periods=25).mean()
            ax.plot(b, color=style.CYCLE[i], lw=1.2, label=LABEL[e])
        ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("Realised / predicted var.")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=8, handlelength=1.5)
    style.save_figure(fig, fig_dir / f"risk_bias_time{suffix}")
    plt.close(fig)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
