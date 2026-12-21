"""Figure: simulated learning curves (half nonlinear truth) with a stationary and with a drifting truth.

Stationary: sim_capacity_rep*.csv (rho = 0.5). Drifting: sim_drift16_rep*.csv and sim_drift8_rep*.csv, where the truth has correlation 0.5
with itself 16 or 8 years apart and the test covers the 2 years after training.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

D = JIAHENG_DIR / "results" / "diagnostics"
LAB = {"ridge": "Ridge", "rf_ridge": "RF ridge", "mlp_64": "MLP, width 64", "mlp_512": "MLP, width 512"}
STYLE = {"ridge": ("s", "-"), "rf_ridge": ("D", "-"), "mlp_64": ("o", "--"), "mlp_512": ("^", "--")}


def main():
    st = pd.concat(pd.read_csv(f) for f in sorted(D.glob("sim_capacity_rep*.csv")))
    dr8 = pd.concat(pd.read_csv(f) for f in sorted(D.glob("sim_drift8_rep*.csv")))
    panels = {"(a) Stationary truth": st[(st.rho == 0.5) & (st.years <= dr8.years.max())]}
    f16 = sorted(D.glob("sim_drift16_rep*.csv"))
    if f16:
        d16 = pd.concat(pd.read_csv(f) for f in f16)
        panels["(b) Slow drift (0.5 after 16 years)"] = d16[d16.years <= 16]
    # the rotating truth is negatively correlated with itself beyond 1.5 drift periods, so only windows up to one
    # drift period are shown (every training day's truth then has correlation >= 0.5 with today's)
    panels[f"({'bc'[len(panels) - 1]}) Fast drift (0.5 after 8 years)"] = dr8[dr8.years <= 8]
    set_style()
    fig, axs = plt.subplots(1, len(panels), figsize=(7.4, 2.8), sharey=True)
    for ax, (title, s) in zip(axs, panels.items()):
        s = s.assign(rel=s.test_ic / s.oracle_ic)
        for k, (m, lab) in enumerate(LAB.items()):
            g = s[s.model == m].groupby("years").rel
            mu, se = g.mean(), g.std() / np.sqrt(g.count())
            mk, ls = STYLE[m]
            ax.errorbar(mu.index, mu * 100, yerr=se * 100, marker=mk, ms=3, lw=1, ls=ls, capsize=1.5,
                        color=CYCLE[k], label=lab)
        ax.axvline(8, color="0.7", lw=0.6)
        ax.set_xscale("log", base=2)
        yrs = sorted(s.years.unique())
        ax.set_xticks(yrs)
        ax.set_xticklabels([str(int(v)) for v in yrs])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Training years (most recent)")
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("Test IC in % of oracle IC")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_sim_drift")


if __name__ == "__main__":
    main()
