"""MLP capacity on S2 with the 8-year window, development period 2006 to 2015 (single seed, all other settings
frozen from the search): (a) mean daily rank IC with 95% stationary block bootstrap intervals against the width of
both hidden layers, (b) against the depth at width 32. Saved to results/dl/capacity_table.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

D = JIAHENG_DIR / "results" / "dl"
WIDTH = {8: ("W_mlp_S2_w8_h8", 185), 16: ("W_mlp_S2_w8_h16", 625), 32: ("W_mlp_S2_w8", 2273),
         64: ("W_mlp_S2_w8_h64", 8641), 128: ("W_mlp_S2_w8_h128", 33665), 256: ("W_mlp_S2_w8_h256", 132865),
         512: ("W_mlp_S2_w8_h512", 527873), 1024: ("W_mlp_S2_w8_h1024", 2104321),
         2048: ("W_mlp_S2_w8_h2048", 8402945)}
DEPTH = {1: ("W_mlp_S2_w8_l1", 1217), 2: ("W_mlp_S2_w8", 2273), 4: ("W_mlp_S2_w8_l4", 4385)}


def stat(f):
    s = pd.read_parquet(D / f"ic_{f}.parquet")["ic"]
    s.index = pd.to_datetime(s.index)
    x = s.loc["2006-01-01":"2015-12-31"].dropna().to_numpy()
    b = politis_white_block_length(x[:, None])
    r = x[stationary_bootstrap_indices(len(x), b, 10000, np.random.default_rng(0))].mean(1)
    lo, hi = np.quantile(r, [0.025, 0.975])
    return x.mean(), lo, hi


rows = [dict(kind="width", value=k, params=n, **dict(zip(["ic", "lo", "hi"], stat(f)))) for k, (f, n) in WIDTH.items()]
rows += [dict(kind="depth", value=k, params=n, **dict(zip(["ic", "lo", "hi"], stat(f)))) for k, (f, n) in DEPTH.items()]
tab = pd.DataFrame(rows)
tab.to_csv(D / "capacity_table.csv", index=False)
print(tab.round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(118 * MM, 40 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[2.3, 1]))
for a, kind, xlab in [(ax[0], "width", "Width of each hidden layer, depth 2 (parameters below)"), (ax[1], "depth", "Depth, width 32")]:
    t = tab[tab.kind == kind].reset_index(drop=True)
    x = np.arange(len(t))
    col = [ORANGE if v == (32 if kind == "width" else 2) else NAVY for v in t.value]
    a.fill_between(x, t.lo * 100, t.hi * 100, color=GRAY, alpha=0.15, lw=0)
    a.plot(x, t.ic * 100, color=NAVY, lw=0.9)
    a.scatter(x, t.ic * 100, color=col, s=12, zorder=3)
    a.set_xticks(x, [f"{v}\n{n/1e3:.1f}k" if n < 1e6 else f"{v}\n{n/1e6:.1f}M" for v, n in zip(t.value, t.params)])
    a.tick_params(axis="x", labelsize=6.2)
    a.set_xlabel(xlab)
    a.set_ylim(0, 4.2)
    if kind == "width":
        a.set_ylabel(r"Mean daily rank IC ($\times 10^{-2}$)")
    a.set_title("(a) Width" if kind == "width" else "(b) Depth", fontsize=7, loc="left")
save(fig, "fig_capacity")
