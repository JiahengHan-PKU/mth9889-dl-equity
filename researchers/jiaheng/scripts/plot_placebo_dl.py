"""Figure: placebo distributions of the development IC with labels permuted within each day, for the deep model
(small MLP, 8-year window, 5 seeds, 100 runs of run_dl.py --stage P) and for ridge (200 runs, placebo_ridge.py)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

RES = JIAHENG_DIR / "results"


def main():
    dl = pd.read_csv(RES / "diagnostics" / "placebo_dl.csv").ic
    dl_real = pd.read_parquet(RES / "dl" / "ic_W_mlp_S2_w8.parquet")["ic"].mean()
    r = pd.read_csv(RES / "diagnostics" / "placebo_ridge.csv")
    rd_real, rd = r[r.seed < 0].dev_ic.iloc[0], r[r.seed >= 0].dev_ic
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    bins = np.linspace(-0.03, 0.035, 27) * 100
    for ax, null, real, title in [(axs[0], dl, dl_real, "(a) Deep model: small MLP"),
                                  (axs[1], rd, rd_real, "(b) Reference: ridge")]:
        n, _, _ = ax.hist(null * 100, bins=bins, color=CYCLE[0], alpha=0.8, label=f"permuted labels ({len(null)} runs)")
        ax.axvline(real * 100, color=CYCLE[3], lw=1.5, label="real labels")
        p = (1 + (null >= real).sum()) / (1 + len(null))
        ax.set_title(f"{title}, p = {p:.3f}")
        ax.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
        ax.set_ylim(0, n.max() * 1.45)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    axs[0].set_ylabel("Number of runs")
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_placebo_dl")


if __name__ == "__main__":
    main()
