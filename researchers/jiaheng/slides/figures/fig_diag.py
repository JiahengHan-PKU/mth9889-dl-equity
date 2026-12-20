"""Why width does not help, S2 with the 8-year window, 2006 to 2015 (from scripts/diag_mlp.py):
(a) mean daily rank correlation of each network's scores with ridge, and the rank IC of the part of each score that
the other model cannot explain (network beyond ridge, ridge beyond network); (b) mean rank IC by year of ridge, the
small and the wide MLP and v0, with the number of S2 features as bars."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save

RES = Path(__file__).resolve().parents[2] / "results"
G = RES / "dl" / "diag"
C = pd.read_parquet(G / "daily_corr_ic.parquet").mean()
R = pd.read_parquet(G / "daily_residual_ic.parquet").mean()
Y = pd.read_csv(G / "by_year.csv", index_col=0)
v0 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
v0.index = pd.to_datetime(v0.index)
v0 = v0.loc["2006-01-01":"2015-12-31"]
Y["v0"] = v0.groupby(v0.index.year).mean()

fig, ax = plt.subplots(1, 2, figsize=(122 * MM, 44 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.35]))
a = ax[0]
nets = ["MLP-32", "MLP-512", "MLP-1024"]
x = np.arange(3)
a.bar(x - 0.19, [R[f"{n} beyond ridge"] * 100 for n in nets], 0.36, color=ORANGE, label="network beyond ridge")
a.bar(x + 0.19, [R[f"ridge beyond {n}"] * 100 for n in nets], 0.36, color=GRAY, label="ridge beyond network")
for i, n in enumerate(nets):
    a.text(i, 1.33, rf"$\rho$ = {C[f'Ridge|{n}']:.2f}", ha="center", fontsize=6, color=NAVY)
a.set_xticks(x, nets)
a.set_ylim(0, 1.5)
a.set_ylabel(r"Residual rank IC ($\times 10^{-2}$)")
a.legend(frameon=False, fontsize=5.8, loc="upper left", bbox_to_anchor=(0, 0.92))
a.set_title("(a) What each model adds to the other", fontsize=7, loc="left")
a = ax[1]
yrs = Y.index.to_numpy()
b = a.twinx()
b.bar(yrs, Y.n_features, 0.6, color=LIGHT, zorder=0)
b.set_ylabel("S2 features", color=GRAY, fontsize=6.5)
b.tick_params(axis="y", labelsize=6, colors=GRAY)
b.set_ylim(0, 420)
a.set_zorder(b.get_zorder() + 1)
a.patch.set_visible(False)
for col, lab, c, ls in [("ic_Ridge", "Ridge", GRAY, "-"), ("ic_MLP-32", "MLP-32", ORANGE, "-"),
                        ("ic_MLP-1024", "MLP-1024", NAVY, "-"), ("v0", "v0", GRAY, (0, (3, 2)))]:
    a.plot(yrs, Y[col] * 100, color=c, ls=ls, lw=1.1, marker="o", ms=2.4, label=lab)
a.axhline(0, color="black", lw=0.5)
a.set_xticks(yrs, [f"'{str(y)[2:]}" for y in yrs])
a.set_ylabel(r"Mean rank IC ($\times 10^{-2}$)")
a.set_ylim(-4, 7.8)
a.legend(frameon=False, fontsize=5.8, ncol=4, loc="upper left", columnspacing=0.8, handlelength=1.6)
a.set_title("(b) IC by year and number of S2 features", fontsize=7, loc="left")
save(fig, "fig_diag")
