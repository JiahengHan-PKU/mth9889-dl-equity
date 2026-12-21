"""How long the alpha lasts, development period 2006 to 2015:
(a) marginal rank IC of the bagged MLP with the FF5 residual return of each single day h after the trade (h = 1 is
day t+2), 95% intervals; (b) ridge and random-feature ridge trained on labels of H days, IC with the 5-day label;
(c) rolling dollar, beta and sector neutral rank books held as L daily tranches, gross and net Sharpe (AUM $10M,
Y = 1), 95% band for net, against the net Sharpe of the optimizer book."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
h = pd.read_csv(RES / "monetisation" / "horizon_ic.csv")
h = h[(h.signal == "Bagged MLP") & (h.view == "marginal") & (h.h <= 10)]
lab = pd.read_csv(RES / "diagnostics" / "horizon_signals.csv")
g = pd.read_csv(RES / "monetisation" / "ls_grid.csv")
g = g[(g.hl == 0) & (g.aum == 1e7)].sort_values("L")
opt = pd.read_csv(RES / "monetisation" / "final_metrics.csv").iloc[0]["Sharpe"]

fig, axs = plt.subplots(1, 3, figsize=(141 * MM, 40 * MM), gridspec_kw=dict(wspace=0.42))
fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.21)
ax = axs[0]
c = [ORANGE if p < 0.05 else LIGHT for p in h.p]
ax.bar(h.h, h.ic * 100, 0.65, color=c, edgecolor=[ORANGE if p < 0.05 else GRAY for p in h.p], linewidth=0.5)
ax.errorbar(h.h, h.ic * 100, yerr=1.96 * h.se * 100, fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
ax.axvspan(0.5, 5.5, color=NAVY, alpha=0.06, lw=0)
ax.text(3, 1.75, "training label", ha="center", fontsize=6.4, color=NAVY)
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks(range(1, 11))
ax.set_xlabel("Day after the trade, $h$")
ax.set_ylabel(r"Marginal IC ($\times10^{-2}$)")
ax.set_ylim(-0.6, 2.0)
ax.set_title("(a) Signal decay", pad=4)

ax = axs[1]
x = np.arange(5)
for m, col, mk, name in (("ridge", GRAY, "s", "Ridge"), ("rfridge", NAVY, "o", "RF ridge")):
    s = lab[lab.model == m].sort_values("horizon")
    ax.plot(x, s.ic_main5 * 100, "-", color=col, marker=mk, ms=3, label=name)
ax.axvline(2, color=ORANGE, lw=0.6, ls="--")
ax.text(2.1, 3.17, "adopted", color=ORANGE, fontsize=6.4)
ax.set_xticks(x, [1, 3, 5, 10, 20])
ax.set_xlabel("Training label horizon $H$ (days)")
ax.set_ylabel(r"IC on 5-day label ($\times10^{-2}$)")
ax.set_ylim(1.5, 3.3)
ax.legend(loc="lower left", handlelength=1.4)
ax.set_title("(b) Faster or slower labels", pad=4)

ax = axs[2]
ax.plot(g.L, g.sharpe_gross, "-", color=GRAY, marker="s", ms=2.5, label="Gross")
ax.plot(g.L, g.sharpe_net, "-", color=NAVY, marker="o", ms=2.5, label="Net")
ax.fill_between(g.L, g.sharpe_net_lo, g.sharpe_net_hi, color=NAVY, alpha=0.10, lw=0)
ax.axhline(opt, color=ORANGE, lw=0.9, ls="--", label=f"Optimizer, net {opt:.2f}")
ax.axhline(0, color="black", lw=0.5)
ax.set_xticks([1, 3, 5, 7, 10, 15])
ax.set_xlabel("Holding period $L$ (days)")
ax.set_ylabel("Sharpe ratio")
ax.set_ylim(-1.5, 4.4)
ax.legend(loc="upper right", handlelength=1.4, ncol=1, labelspacing=0.25)
ax.set_title("(c) Rolling books", pad=4)
save(fig, "fig_horizon")
