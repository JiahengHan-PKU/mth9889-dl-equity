"""Figure: simulated learning curves of ridge, random-feature ridge and MLPs (output of sim_capacity.py)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

LAB = {"ridge": "Ridge", "rf_ridge": "RF ridge", "mlp_64": "MLP, width 64", "mlp_512": "MLP, width 512"}
STYLE = {"ridge": ("s", "-"), "rf_ridge": ("D", "-"), "mlp_64": ("o", "--"), "mlp_512": ("^", "--")}


def main():
    d = pd.concat(pd.read_csv(f) for f in sorted((JIAHENG_DIR / "results" / "diagnostics").glob("sim_capacity_rep*.csv")))
    rhos = sorted(d.rho.unique())
    set_style()
    fig, axs = plt.subplots(1, len(rhos), figsize=(7.4, 2.7), sharey=True)
    axs = np.atleast_1d(axs)
    titles = {0.0: "(a) Linear truth", 0.5: "(b) Half nonlinear", 1.0: "(c) Purely nonlinear"}
    for ax, rho in zip(axs, rhos):
        s = d[d.rho == rho]
        orc = s.groupby("years").oracle_ic.mean()
        ax.plot(orc.index, orc * 100, color="0.5", lw=0.8, ls=":", label="Oracle")
        for k, (m, lab) in enumerate(LAB.items()):
            g = s[s.model == m].groupby("years").test_ic
            mu, se = g.mean(), g.std() / np.sqrt(g.count())
            mk, ls = STYLE[m]
            ax.errorbar(mu.index, mu * 100, yerr=se * 100, marker=mk, ms=3, lw=1, ls=ls, capsize=1.5,
                        color=CYCLE[k], label=lab)
        f5 = sorted((JIAHENG_DIR / "results" / "diagnostics").glob("sim_seeds5_rep*.csv"))
        if rho == 0.5 and f5:
            e = pd.concat(pd.read_csv(f) for f in f5)
            g = e[e.model == "mlp_512"].groupby("years").test_ic
            mu, se = g.mean(), g.std() / np.sqrt(g.count())
            ax.errorbar(mu.index, mu * 100, yerr=se * 100, marker="v", ms=3, lw=1, ls=":", capsize=1.5,
                        color="k", label="MLP, width 512, 5 seeds")
        ax.axvline(8, color="0.7", lw=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(s.years.unique()))
        ax.set_xticklabels([str(int(v)) for v in sorted(s.years.unique())])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Training years")
        ax.set_title(titles.get(rho, f"rho = {rho}"))
    axs[0].set_ylabel(r"Test rank IC ($\times 10^{-2}$)")
    h, l = axs[1].get_legend_handles_labels() if len(axs) > 1 else axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_sim_capacity")


if __name__ == "__main__":
    main()
