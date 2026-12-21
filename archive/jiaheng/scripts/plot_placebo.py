"""Figure: placebo distribution of the ridge dev IC against the real IC (output of placebo_ridge.py)."""
import matplotlib.pyplot as plt
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style


def main():
    d = pd.read_csv(JIAHENG_DIR / "results" / "diagnostics" / "placebo_ridge.csv")
    real, null = d[d.seed < 0].dev_ic.iloc[0], d[d.seed >= 0].dev_ic
    set_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    n, _, _ = ax.hist(null * 100, bins=25, color=CYCLE[0], alpha=0.8, label=f"shuffled labels ({len(null)} runs)")
    ax.axvline(real * 100, color=CYCLE[3], lw=1.5, label="real labels")
    ax.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
    ax.set_ylabel("Number of runs")
    ax.set_ylim(0, n.max() * 1.4)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_placebo")


if __name__ == "__main__":
    main()
