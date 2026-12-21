"""Why width does not help, S2 with the 8-year window, 2006 to 2015 (from scripts/diag_mlp.py):
(a) mean daily rank correlation of each network's scores with ridge, and the rank IC of the part of each score that
the other model cannot explain (network beyond ridge, ridge beyond network); (b) mean rank IC by year of ridge, the
small and the wide MLP and v0 with block bootstrap standard errors, the number of S2 features below each year."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
G = RES / "dl" / "diag"
Cd = pd.read_parquet(G / "daily_corr_ic.parquet")
C = Cd.mean()
R = pd.read_parquet(G / "daily_residual_ic.parquet").mean()
Y = pd.read_csv(G / "by_year.csv", index_col=0)
v0 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
v0.index = pd.to_datetime(v0.index)
v0 = v0.loc["2006-01-01":"2015-12-31"]
Y["v0"] = v0.groupby(v0.index.year).mean()
Cd["v0"] = v0.reindex(Cd.index)


def se(x):
    x = x.dropna().to_numpy()
    b = politis_white_block_length(x[:, None])
    return x[stationary_bootstrap_indices(len(x), b, 4000, np.random.default_rng(0))].mean(1).std()


for col in ["ic_Ridge", "ic_MLP-32", "ic_MLP-1024", "v0"]:
    Y[col + "_se"] = Cd[col].groupby(Cd.index.year).apply(se)
print(Y.round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(122 * MM, 48 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.6]))
a = ax[0]
nets = ["MLP-32", "MLP-512", "MLP-1024"]
x = np.arange(3)
a.bar(x - 0.19, [R[f"{n} beyond ridge"] * 100 for n in nets], 0.36, color=ORANGE, label="network beyond ridge")
a.bar(x + 0.19, [R[f"ridge beyond {n}"] * 100 for n in nets], 0.36, color=GRAY, label="ridge beyond network")
for i, n in enumerate(nets):
    top = max(R[f"{n} beyond ridge"], R[f"ridge beyond {n}"]) * 100
    a.text(i, top + 0.05, rf"$\rho$ = {C[f'Ridge|{n}']:.2f}", ha="center", va="bottom", fontsize=6, color=NAVY)
a.set_xticks(x, nets)
a.set_ylim(0, 1.5)
a.set_ylabel(r"Residual rank IC ($\times 10^{-2}$)")
a.legend(frameon=False, fontsize=5.8, loc="upper left", borderaxespad=0.2)
a.set_title("(a) What each model adds to the other", fontsize=7, loc="left")
a = ax[1]
yrs = Y.index.to_numpy()
for k, (col, lab, c, mk, ls, mfc) in enumerate([("ic_Ridge", "Ridge", GRAY, "s", "-", GRAY),
                                               ("ic_MLP-32", "MLP-32", ORANGE, "o", "-", ORANGE),
                                               ("ic_MLP-1024", "MLP-1024", NAVY, "^", "-", NAVY),
                                               ("v0", "v0", "black", "D", (0, (3, 2)), "white")]):
    xo = yrs + (k - 1.5) * 0.17
    a.plot(xo, Y[col] * 100, color=c, ls=ls, lw=0.9, alpha=0.9)
    a.errorbar(xo, Y[col] * 100, yerr=Y[col + "_se"] * 100, fmt=mk, ms=3.2, mfc=mfc, mec=c, mew=0.8, color=c,
               elinewidth=0.7, capsize=1.2, label=lab)
a.axhline(0, color="black", lw=0.5)
a.axvspan(2013.5, 2015.5, color=LIGHT, alpha=0.6, lw=0, zorder=0)
a.set_xticks(yrs, [f"{y}\n{int(n)}" for y, n in zip(yrs, Y.n_features)])
a.tick_params(axis="x", labelsize=5.8)
a.set_xlabel("Year, number of S2 features below", fontsize=6.5)
a.set_ylabel(r"Mean rank IC ($\times 10^{-2}$)")
a.set_ylim(-6, 11)
a.legend(frameon=False, fontsize=6.2, ncol=4, loc="upper left", columnspacing=1.0, handlelength=1.4,
         borderaxespad=0.2)
a.set_title("(b) IC by year with one standard error", fontsize=7, loc="left")
save(fig, "fig_diag")
