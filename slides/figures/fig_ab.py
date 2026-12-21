"""A/B test illustration on real data: bagged MLP (B) against the corrected baseline v0 (A), daily rank IC,
development period 2006 to 2015. Two small panels for the protocol slide: the cumulative daily IC difference and
the stationary block bootstrap distribution of its mean under the null."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
b = pd.read_parquet(RES / "dl" / "ic_W_mlp_S2_w8_bag20.parquet")["ic"]
a = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
a.index, b.index = pd.to_datetime(a.index), pd.to_datetime(b.index)
d = (b - a).dropna()
d = d.loc["2006-01-01":"2015-12-31"]
x = d.to_numpy()
block = politis_white_block_length(x[:, None])
idx = stationary_bootstrap_indices(len(x), block, 10000, np.random.default_rng(0))
reps = x[idx].mean(axis=1) - x.mean()          # recentred: distribution of the mean under H0
p = float((reps >= x.mean()).mean())
print(f"days {len(x)}, mean diff {x.mean():.4f}, block {block:.1f}, one-sided p {p:.4f}")

fig, ax = plt.subplots(figsize=(44 * MM, 24 * MM), layout="constrained")
ax.plot(d.cumsum(), color=NAVY, lw=0.9)
ax.axhline(0, color="black", lw=0.4)
ax.set_ylabel(r"$\sum_{s\leq t} d_s$", fontsize=6.5)
ax.xaxis.set_major_locator(mdates.YearLocator(3))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.tick_params(labelsize=6)
save(fig, "fig_ab_diff")

fig, ax = plt.subplots(figsize=(44 * MM, 24 * MM), layout="constrained")
r = reps
dbar = x.mean()
bins = np.linspace(min(r.min(), -dbar * 1.1), max(r.max(), dbar * 1.15), 45)
ax.hist(r, bins=bins, color=LIGHT, edgecolor="white", lw=0.2)
ax.hist(r[r >= dbar], bins=bins, color=ORANGE)
ax.axvline(dbar, color=NAVY, lw=1.0)
top = ax.get_ylim()[1]
ax.text(dbar + 0.0012, top * 0.97, rf"$\bar d = {dbar:.4f}$", color=NAVY, fontsize=6.2, ha="left", va="top")
ax.annotate(rf"$p = {p:.3f}$", xy=(dbar + 0.0012, top * 0.04), xytext=(dbar + 0.0035, top * 0.5),
            color=ORANGE, fontsize=6.4, ha="left", va="center",
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.7, mutation_scale=5))
ax.set_xlim(bins[0], dbar + 0.0175)
ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02, 0.03], ["−0.02", "−0.01", "0", "0.01", "0.02", "0.03"])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel(r"$\bar d^{\,*}$ under $H_0$", fontsize=6.5)
ax.tick_params(labelsize=6)
save(fig, "fig_ab_boot")
