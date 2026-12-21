"""Figure: placebo distributions of the development IC with labels permuted within each day.

(a) adopted bagged MLP (20 block bootstraps, 100 runs of run_dl.py --stage P --bootstrap --seeds 20),
(b) small MLP with 5 seeds (100 runs), (c) reference ridge (200 runs, placebo_ridge.py). The per-run ICs of the deep
placebos are read from results/dl/placebo and written to results/diagnostics/placebo_dl.csv (5 seeds) and
placebo_dl_bag.csv (bagged).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, PALETTE, save_figure, set_style

RES = JIAHENG_DIR / "results"


def null_ics(pattern):
    files = sorted((RES / "dl" / "placebo").glob(pattern))
    return pd.Series([pd.read_parquet(f)["ic"].mean() for f in files])


def main():
    bag = null_ics("ic_P_A_mlp_S2_w8_bag20_*.parquet")
    mlp = null_ics("ic_P_A_mlp_S2_w8_[0-9]*.parquet")
    mlp.rename("ic").rename_axis("run").reset_index().to_csv(RES / "diagnostics" / "placebo_dl.csv", index=False)
    bag.rename("ic").rename_axis("run").reset_index().to_csv(RES / "diagnostics" / "placebo_dl_bag.csv", index=False)
    bag_real = pd.read_parquet(RES / "dl" / "ic_W_mlp_S2_w8_bag20.parquet")["ic"].mean()
    mlp_real = pd.read_parquet(RES / "dl" / "ic_W_mlp_S2_w8.parquet")["ic"].mean()
    r = pd.read_csv(RES / "diagnostics" / "placebo_ridge.csv")
    rd_real, rd = r[r.seed < 0].dev_ic.iloc[0], r[r.seed >= 0].dev_ic
    set_style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True)
    bins = np.linspace(-0.03, 0.035, 27) * 100
    for ax, null, real, title in [(axs[0], bag, bag_real, "(a) Bagged MLP (adopted)"),
                                  (axs[1], mlp, mlp_real, "(b) Small MLP, 5 seeds"),
                                  (axs[2], rd, rd_real, "(c) Ridge (reference)")]:
        n, _, _ = ax.hist(null * 100, bins=bins, color=PALETTE["sky"], alpha=0.8, edgecolor="white", lw=0.3,
                          label=f"Permuted labels ({len(null)} runs)")
        ax.axvline(real * 100, color=CYCLE[3], lw=1.4, label=f"Real labels (IC = {100 * real:.2f})")
        p = (1 + (null >= real).sum()) / (1 + len(null))
        ax.set_title(f"{title}, p = {p:.3f}", fontsize=9)
        ax.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
        ax.set_ylim(0, n.max() * 1.6)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(fontsize=6, frameon=False, loc="upper left")
        print(title, "runs", len(null), "mean %.4f sd %.4f max %.4f real %.4f p %.4f"
              % (null.mean(), null.std(), null.max(), real, p))
    axs[0].set_ylabel("Number of runs")
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_placebo_dl")


if __name__ == "__main__":
    main()
