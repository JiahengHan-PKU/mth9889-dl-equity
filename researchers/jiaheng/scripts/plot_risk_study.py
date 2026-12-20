"""Figures of the covariance study (development period 2006-2015).

risk_gmv_vol       realised volatility of the capped long-only GMV and of the unconstrained GMV per estimator,
                   with 95% stationary-bootstrap intervals
risk_bias_time     one-year rolling bias statistic (realised over predicted variance) of the capped GMV and of
                   random long-only portfolios

Usage: python plot_risk_study.py [--tag TAG]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import style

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

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, tag, title in zip(axes, ("gmv", "ugmv"), ("(a) Long-only GMV, 2% name and 25% sector caps",
                                                      "(b) Unconstrained GMV")):
        v = 100 * summ.loc[order, f"vol_{tag}"].to_numpy()
        lo = 100 * summ.loc[order, f"vol_{tag}_lo"].to_numpy()
        hi = 100 * summ.loc[order, f"vol_{tag}_hi"].to_numpy()
        ref = 100 * summ.loc["nls", f"vol_{tag}"]
        ax.axvline(ref, color=style.PALETTE["grey"], lw=0.8, ls="--", zorder=1)
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="o", ms=4, color=style.PALETTE["blue"], ecolor="0.35",
                    elinewidth=1.0, capsize=2, zorder=3)
        for k, e in enumerate(order):
            p = summ.loc[e].get(f"p_{tag}_vs_nls", np.nan)
            if np.isfinite(p):
                ax.annotate(f"p={p:.2f}", (hi[k], y[k]), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=7, color="0.25")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Realised volatility, % per year")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABEL[e] for e in order])
    lo_all = 100 * summ[["vol_gmv_lo", "vol_ugmv_lo"]].min().min()
    hi_all = 100 * summ[["vol_gmv_hi", "vol_ugmv_hi"]].max().max()
    for ax in axes:
        ax.set_xlim(lo_all - 0.5, hi_all + 2.5)
    style.save_figure(fig, fig_dir / f"risk_gmv_vol{suffix}")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    for ax, col, title in zip(axes, ("bias_gmv", "bias_rand_mean"),
                              ("(a) Long-only capped GMV", "(b) Random long-only portfolios (mean of 100)")):
        for i, e in enumerate(SHOWN):
            d = df[df.estimator == e].set_index("date").sort_index()
            b = d["rv_gmv"] / d["pred_gmv"] if col == "bias_gmv" else d[col]
            ax.plot(b.rolling(50, min_periods=25).mean(), color=style.CYCLE[i], lw=1.2, label=LABEL[e])
        ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        ax.set_ylabel("Realised / predicted var.")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=8, handlelength=1.5)
    style.save_figure(fig, fig_dir / f"risk_bias_time{suffix}")
    plt.close(fig)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
