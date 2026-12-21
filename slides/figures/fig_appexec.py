"""Appendix heatmaps of chapter 8: (1) optimizer tuning on 2003 to 2005, net Sharpe over cost aversion kappa and
signal half-life; (2) rolling rank books 2006 to 2015, net Sharpe over holding period L and half-life (AUM $10M)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "monetisation"


def heat(t, rows, cols, rlab, clab, best, name, title, vmin, vmax):
    v = t.pivot(index=rows, columns=cols, values="sharpe_net")
    fig, ax = plt.subplots(figsize=(62 * MM, 50 * MM))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.18)
    ax.imshow(v.to_numpy(), cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            x = v.iat[i, j]
            b = (v.index[i], v.columns[j]) == best
            ax.text(j, i, f"{x:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.6,
                    color=ORANGE if b else "black",
                    fontweight="bold" if b else "normal")
    ax.set_xticks(range(v.shape[1]), [f"{c:g}" for c in v.columns])
    ax.set_yticks(range(v.shape[0]), [f"{r:g}" for r in v.index])
    ax.set_xlabel(clab)
    ax.set_ylabel(rlab)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, pad=4)
    save(fig, name)


heat(pd.read_csv(RES / "opt_tune.csv"), "kappa", "hl", r"Cost aversion $\kappa$", "Signal half-life (days)",
     (2.0, 0), "fig_opttune", "Net Sharpe, 2003 to 2005", 0.0, 3.2)
g = pd.read_csv(RES / "ls_grid.csv")
heat(g[g.aum == 1e7], "L", "hl", "Holding period $L$ (days)", "Signal half-life (days)",
     (10, 0), "fig_lsgrid", "Net Sharpe, 2006 to 2015", -1.5, 2.2)
