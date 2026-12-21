"""Why the book is FF5 neutral, development period 2006 to 2015, bagged MLP signal, same optimizer and costs:
(a) net Sharpe ratio with 95% stationary block bootstrap intervals of the market, the long-only book and the two
long-short books (dollar, market beta and sector neutral, or dollar, five FF5 betas and sector neutral);
(b) realized daily FF5 loadings of each book (OLS of net excess returns on the five factors).
Saved to results/monetisation/neutral_table.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.data import build_dataset
from eqdl.stats import bootstrap_test
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "monetisation"
D = RES / "daily"
ds = build_dataset()
ff = ds.panel.ff
rf = ff["RF"]
FAC = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]

lo = pd.read_parquet(D / "opt_compare_ff5_hl0_kappa2.0_neutralff5_signalbag_long_onlyTrue.parquet").net
idx = lo.index
books = {
    "Market": ff["Mkt-RF"].reindex(idx),
    "Long-only": lo - rf.reindex(idx),
    "L/S, market\nand sector": pd.read_parquet(D / "opt_neutral_hl0_kappa2.0_neutralbs.parquet").net,
    "L/S, FF5\nand sector": pd.read_parquet(D / "opt_neutral_hl0_kappa2.0_neutralff5.parquet").net,
}
rows = []
X = np.column_stack([np.ones(len(idx)), ff[FAC].reindex(idx).to_numpy()])
for name, r in books.items():
    r = r.reindex(idx).fillna(0)
    b = bootstrap_test(r, "sharpe", "greater", n_boot=10000, periods_per_year=252)
    beta = np.linalg.lstsq(X, r.to_numpy(), rcond=None)[0][1:]
    cum = (1 + r).cumprod()
    rows.append(dict(book=name.replace("\n", " "), sharpe=b.estimate, lo=b.ci[0], hi=b.ci[1],
                     vol=r.std() * np.sqrt(252), maxdd=(cum / cum.cummax() - 1).min(),
                     **{f: v for f, v in zip(FAC, beta)}))
t = pd.DataFrame(rows)
t.to_csv(RES / "neutral_table.csv", index=False)
print(t.round(3).to_string(index=False))

fig = plt.figure(figsize=(64 * MM, 62 * MM))
ax = fig.add_axes([0.20, 0.625, 0.77, 0.305])
names = list(books)
col = [GRAY, LIGHT, NAVY, ORANGE]
x = np.arange(len(names))
ax.bar(x, t.sharpe, 0.62, color=col, edgecolor=[GRAY, GRAY, NAVY, ORANGE], linewidth=0.5)
ax.errorbar(x, t.sharpe, yerr=[t.sharpe - t.lo, t.hi - t.sharpe], fmt="none", ecolor="black", elinewidth=0.6, capsize=2)
for i, (s, h) in enumerate(zip(t.sharpe, t.hi)):
    ax.text(i, h + 0.06, f"{s:.2f}", ha="center", va="bottom", fontsize=6.6, color=ORANGE if i == 3 else "black",
            fontweight="bold" if i == 3 else "normal")
ax.set_xticks(x, names, fontsize=6.2)
ax.set_ylabel("Net Sharpe ratio")
ax.set_ylim(-0.4, 2.0)
ax.axhline(0, color="black", lw=0.5)
ax.set_title("(a) Net Sharpe, 2006 to 2015", pad=4)

ax = fig.add_axes([0.25, 0.08, 0.72, 0.31])
L = t[FAC].to_numpy()[1:]
im = ax.imshow(L, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
for i in range(L.shape[0]):
    for j in range(L.shape[1]):
        ax.text(j, i, f"{L[i, j]:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.4,
                color="white" if abs(L[i, j]) > 0.55 else "black")
ax.set_xticks(range(5), ["Mkt", "SMB", "HML", "RMW", "CMA"])
ax.set_yticks(range(3), ["Long-only", "L/S, market\nand sector", "L/S, FF5\nand sector"], fontsize=6.2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("(b) Realized FF5 loadings", pad=4)
save(fig, "fig_neutral")
