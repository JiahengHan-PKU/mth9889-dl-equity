"""Trading costs of the adopted long-short book (bagged MLP, FF5 neutral, kappa 2), development period 2006 to 2015:
(a) annual gross return, the three cost components and the net return at AUM $10M with impact coefficient Y = 1;
(b) net Sharpe ratio against AUM for Y in {0.5, 1, 1.5}, 95% stationary block bootstrap band for Y = 1."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "monetisation"
d = pd.read_parquet(RES / "daily" / "opt_compare_ff5_hl0_kappa2.0_neutralff5_signalbag_long_onlyFalse.parquet")
m = d[["gross", "spread", "fees", "impact", "net"]].mean() * 252 * 100
cap = pd.read_csv(RES / "opt_capacity_ff5.csv")

fig = plt.figure(figsize=(64 * MM, 66 * MM))
ax = fig.add_axes([0.15, 0.62, 0.82, 0.30])
lab = ["Gross", "Spread", "Fees", "Impact", "Net"]
top = [m.gross, m.gross, m.gross - m.spread, m.gross - m.spread - m.fees, m.net]
h = [m.gross, -m.spread, -m.fees, -m.impact, m.net]
bot = [0, top[1] - m.spread, top[2] - m.fees, top[3] - m.impact, 0]
hh = [m.gross, m.spread, m.fees, m.impact, m.net]
col = [GRAY, LIGHT, LIGHT, LIGHT, ORANGE]
ax.bar(range(5), hh, 0.6, bottom=bot, color=col, edgecolor=[GRAY, GRAY, GRAY, GRAY, ORANGE], linewidth=0.5)
for i in range(5):
    v = hh[i] if i in (0, 4) else -hh[i]
    ax.text(i, bot[i] + hh[i] + 0.25, f"{v:.1f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=6.6,
            color=ORANGE if i == 4 else "black", fontweight="bold" if i == 4 else "normal")
ax.set_xticks(range(5), lab)
ax.set_ylabel("% of AUM per year")
ax.set_ylim(0, 11.5)
ax.set_title("(a) Where the gross return goes, \\$10M", pad=4)

ax = fig.add_axes([0.15, 0.10, 0.82, 0.36])
for y, c, ls in ((0.5, GRAY, ":"), (1.0, NAVY, "-"), (1.5, ORANGE, "--")):
    s = cap[cap.y_imp == y].sort_values("aum")
    ax.plot(s.aum, s.sharpe_net, ls, color=c, marker="o", ms=2.5, label=f"$Y = {y:g}$")
    if y == 1.0:
        ax.fill_between(s.aum, s.sharpe_net_lo, s.sharpe_net_hi, color=NAVY, alpha=0.10, lw=0)
ax.axvline(1e7, color=GRAY, lw=0.5, ls="--")
ax.set_xscale("log")
ax.set_xticks([1e6, 1e7, 1e8, 1e9], ["\\$1M", "\\$10M", "\\$100M", "\\$1B"])
ax.minorticks_off()
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Net Sharpe ratio")
ax.set_ylim(-0.5, 1.8)
ax.legend(loc="lower left", ncol=3, handlelength=1.6, columnspacing=0.8)
ax.set_title("(b) Capacity", pad=4)
save(fig, "fig_costs")
print(m.round(2).to_dict())
