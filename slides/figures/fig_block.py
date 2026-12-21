"""Block length for the day-block bootstrap, on the A/B example (bagged MLP minus v0, daily rank IC, 2006 to 2015).
(a) autocorrelation of the daily difference, (b) bootstrap standard error of its mean against the mean block length."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import select_block_length
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
b = pd.read_parquet(RES / "dl" / "ic_W_mlp_S2_w8_bag20.parquet")["ic"]
a = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
a.index, b.index = pd.to_datetime(a.index), pd.to_datetime(b.index)
d = (b - a).dropna().loc["2006-01-01":"2015-12-31"]
x = d.to_numpy()
n = len(x)

res = select_block_length(x[:, None], lambda z: z.mean(axis=-2), n_boot=2000, seed=0, max_block=80, n_grid=24)
print(f"PW {res.politis_white:.1f}, plateau {res.plateau_start}-{res.plateau_end}, chosen {res.chosen}, "
      f"se iid {res.se[0]:.5f}, se chosen {res.se[np.searchsorted(res.grid, res.chosen)]:.5f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(120 * MM, 33 * MM), layout="constrained")
xc = x - x.mean()
lags = np.arange(1, 31)
acf = np.array([np.dot(xc[:-k], xc[k:]) / np.dot(xc, xc) for k in lags])
ax1.bar(lags, acf, color=NAVY, width=0.7)
ax1.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color=LIGHT, alpha=0.6, lw=0, zorder=0)
ax1.axhline(0, color="black", lw=0.4)
ax1.set_xlabel("Lag $k$ (days)")
ax1.set_ylabel(r"Autocorrelation of $d_t$")
ax1.set_title(r"(a) Autocorrelation of $d_t$")

ax2.plot(res.grid, res.se * 1e3, color=NAVY, marker="o", ms=2.5, lw=1)
ax2.axvline(res.chosen, color=ORANGE, lw=1, ls=(0, (3, 2)))
ax2.text(res.chosen * 1.08, res.se.min() * 1e3, f"chosen $b = {res.chosen}$", color=ORANGE, fontsize=6.5,
         va="bottom")
ax2.text(1.25, res.se[0] * 1e3, "i.i.d. bootstrap", color=GRAY, fontsize=6.5, va="center", ha="left")
ax2.set_xscale("log")
ax2.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
ax2.minorticks_off()
ax2.set_xlabel("Mean block length $b$ (days)")
ax2.set_ylabel(r"SE of $\bar d$ ($\times 10^{-3}$)")
ax2.set_title(r"(b) SE of $\bar d$ against block length")
save(fig, "fig_block")
