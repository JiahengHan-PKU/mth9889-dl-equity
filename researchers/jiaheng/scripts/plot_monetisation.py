"""Main monetisation figures (notebook and report style, 600 dpi PNG + PDF).

fig_books: (a) cumulative net return of the FF5-neutral long-short book, bagged MLP vs baseline v0, (b) cost
decomposition of the bagged long-short book across AUM, (c) net Sharpe against AUM for three impact coefficients.
fig_mapping: net Sharpe and transfer coefficient of five forecast-to-alpha mappings and two heuristic books.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, PALETTE, save_figure, set_style
from opt_ls import OUT

set_style()
D = OUT / "daily"
FIG = JIAHENG_DIR / "figures" / "monetisation"
f = lambda s, lo: pd.read_parquet(D / f"opt_compare_ff5_hl0_kappa2.0_neutralff5_signal{s}_long_only{lo}.parquet")
cap = pd.read_csv(OUT / "opt_capacity_ff5.csv")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.25, 1, 1]})
for s, lab, col, ls in (("bag", "Bagged MLP", PALETTE["blue"], "-"), ("v0", "Baseline v0", PALETTE["grey"], "--")):
    d = f(s, False)
    ax[0].plot(d.index, (1 + d.net).cumprod(), color=col, ls=ls, lw=1.1, label=f"{lab}, net")
    ax[0].plot(d.index, (1 + d.gross).cumprod(), color=col, ls=ls, lw=0.6, alpha=0.5, label=f"{lab}, gross")
ax[0].set_yscale("log")
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
ax[0].yaxis.set_major_locator(FixedLocator([0.8, 1, 1.25, 1.5, 2, 2.5]))
ax[0].yaxis.set_minor_locator(NullLocator())
ax[0].yaxis.set_major_formatter(ScalarFormatter())
ax[0].xaxis.set_major_locator(mdates.YearLocator(2))
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax[0].set_ylabel("Growth of \\$1 (log scale)")
ax[0].set_title("(a) Long-short book, AUM \\$10M")
ax[0].legend(fontsize=6.5, loc="upper left")
c = cap[cap.y_imp == 1.0].sort_values("aum")
x = np.arange(len(c))
bottom = np.zeros(len(c))
for k, lab, col in (("spread", "Half-spread", CYCLE[0]), ("fees", "Fees and borrow", CYCLE[1]),
                    ("impact", "Impact", CYCLE[2])):
    ax[1].bar(x, 100 * c[f"ann_{k}"], 0.6, bottom=bottom, color=col, label=lab)
    bottom += 100 * c[f"ann_{k}"].to_numpy()
ax[1].plot(x, 100 * c.ann_gross, "o-", color="k", ms=2.5, lw=0.9, label="Gross return")
ax[1].set_ylabel("% per year")
ax[1].set_title("(b) Gross return and costs")
ax[1].legend(fontsize=6, loc="upper right")
labels = ["1M", "10M", "50M", "100M", "1B"]
for j, (y, ls) in enumerate(((0.5, ":"), (1.0, "-"), (1.5, "--"))):
    g = cap[cap.y_imp == y].sort_values("aum")
    xx = np.arange(len(g)) + (j - 1) * 0.08
    ax[2].errorbar(xx, g.sharpe_net, yerr=[g.sharpe_net - g.sharpe_net_lo, g.sharpe_net_hi - g.sharpe_net],
                   fmt="o", ls=ls, ms=2.5, lw=0.9, capsize=1.5, color=CYCLE[j], label=f"$Y={y}$")
ax[2].axhline(0, color="k", lw=0.5)
ax[2].set_ylabel("Net Sharpe ratio")
ax[2].set_title("(c) Capacity")
ax[2].legend(fontsize=6.5, loc="upper right")
for a in ax[1:]:
    a.set_xticks(x, labels)
    a.set_xlabel("AUM (\\$)")
save_figure(fig, FIG / "fig_books")

m = pd.read_csv(OUT / "opt_mapping_ff5.csv")
h = pd.read_csv(OUT / "heuristic_books.csv")
h = h[h.L == 5]
names = {"z": "Linear $z$", "winsor": "Winsorised $z$", "sqrt": "sign$(z)\\sqrt{|z|}$", "rank": "Rank",
         "quantile": "Top/bottom 20%"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.6, 1]})
lab = [names[k] for k in m.kind] + ["Rank book", "Decile book"]
est = list(m.sharpe_net) + list(h.sharpe_net)
lo = list(m.sharpe_net_lo) + list(h.sharpe_net_lo)
hi = list(m.sharpe_net_hi) + list(h.sharpe_net_hi)
y = np.arange(len(lab))[::-1]
col = [PALETTE["blue"]] * len(m) + [PALETTE["grey"]] * len(h)
for i in range(len(lab)):
    ax[0].errorbar(est[i], y[i], xerr=[[est[i] - lo[i]], [hi[i] - est[i]]], fmt="o", color=col[i], ms=3,
                   capsize=1.5, lw=0.9)
ax[0].set_yticks(y, lab)
ax[0].axvline(0, color="k", lw=0.5)
ax[0].set_xlabel("Net Sharpe ratio, 95% interval")
ax[0].set_title("(a) Optimiser inputs (blue) and heuristic books (grey)")
ax[1].barh(y[:len(m)], m.tc, color=PALETTE["blue"], height=0.6)
ax[1].set_yticks(y[:len(m)], [names[k] for k in m.kind])
ax[1].set_xlabel("Transfer coefficient")
ax[1].set_title("(b) Transfer coefficient")
save_figure(fig, FIG / "fig_mapping")
