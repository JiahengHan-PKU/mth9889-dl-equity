"""Figure: net Sharpe ratio against turnover for the v2 long-short book (output of turnover_study.py)."""
import matplotlib.pyplot as plt
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

R = JIAHENG_DIR / "results" / "monetisation"


def main():
    d = pd.read_csv(R / "turnover_grid.csv")
    v = d[(d.signal == "v2_ridge_rfridge_w8") & (d.book == "long-short")]
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    base = v[v.half_life == 0].sort_values("hold")
    for k, c in enumerate([0, 5, 10, 20]):
        axs[0].plot(base.hold, base[f"sharpe_{c}bps"], marker="o", ms=3, lw=1, color=CYCLE[k], label=f"{c} bps")
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_xscale("log")
    axs[0].set_xticks([1, 3, 5, 10, 20])
    axs[0].set_xticklabels(["1", "3", "5", "10", "20"])
    axs[0].xaxis.set_minor_locator(plt.NullLocator())
    axs[0].set_xlabel("Holding period of each tranche (days)")
    axs[0].set_ylabel("Net Sharpe ratio")
    axs[0].set_title("(a) Raw signal, cost per unit of turnover")
    axs[0].legend(fontsize=7, frameon=False, ncol=2)
    for k, c in enumerate([10, 20]):
        axs[1].scatter(v.turnover_per_year, v[f"sharpe_{c}bps"], s=9, color=CYCLE[k + 2], label=f"{c} bps", lw=0)
    b = v[(v.half_life == 0) & (v.hold == 5)].iloc[0]
    for k, c in enumerate([10, 20]):
        axs[1].scatter([b.turnover_per_year], [b[f"sharpe_{c}bps"]], s=40, facecolor="none",
                       edgecolor="k", lw=0.8, label="current book (5 days, no smoothing)" if k == 0 else None)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_xscale("log")
    axs[1].set_xticks([20, 50, 100, 200, 400])
    axs[1].set_xticklabels(["20", "50", "100", "200", "400"])
    axs[1].xaxis.set_minor_locator(plt.NullLocator())
    axs[1].set_ylim(-1.0, 0.75)
    axs[1].set_xlabel("Turnover per year (log scale)")
    axs[1].set_ylabel("Net Sharpe ratio")
    axs[1].set_title("(b) All smoothing and holding choices")
    axs[1].legend(fontsize=7, frameon=False, loc="lower left")
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_turnover")


if __name__ == "__main__":
    main()
