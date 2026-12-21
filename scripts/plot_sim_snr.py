"""Figure: simulated learning curves (half nonlinear truth) at three signal-to-noise ratios.

Oracle IC 0.05 comes from sim_capacity_rep*.csv (rho = 0.5), 0.10 and 0.20 from sim_snr{ic}_rep*.csv.
Each panel shows the test IC as a fraction of the oracle IC, so the panels share one scale.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

D = JIAHENG_DIR / "results" / "diagnostics"
LAB = {"ridge": "Ridge", "rf_ridge": "RF ridge", "mlp_64": "MLP, width 64", "mlp_512": "MLP, width 512"}
STYLE = {"ridge": ("s", "-"), "rf_ridge": ("D", "-"), "mlp_64": ("o", "--"), "mlp_512": ("^", "--")}


def load():
    base = pd.concat(pd.read_csv(f) for f in sorted(D.glob("sim_capacity_rep*.csv")))
    out = {"0.05": base[base.rho == 0.5]}
    for o in ("0.10", "0.20"):
        fs = sorted(D.glob(f"sim_snr{o}_rep*.csv"))
        if fs:
            out[o] = pd.concat(pd.read_csv(f) for f in fs)
    return out


def main():
    data = load()
    set_style()
    fig, axs = plt.subplots(1, len(data), figsize=(7.4, 2.7), sharey=True)
    axs = np.atleast_1d(axs)
    for j, (ax, (o, s)) in enumerate(zip(axs, data.items())):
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
        ax.set_xlabel("Training years")
        ax.set_title(f"({'abc'[j]}) Oracle IC {float(o):.2f}")
    axs[0].set_ylabel("Test IC in % of oracle IC")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_sim_snr")


if __name__ == "__main__":
    main()
