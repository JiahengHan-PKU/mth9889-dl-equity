"""Bagging, boosting and blending on S2 with the 8-year window, development period 2006 to 2015: mean daily rank IC
with 95% stationary block bootstrap intervals of each combination next to its reference, with the one-sided paired
p-value that the combination beats the reference. Saved to results/dl/ensemble_table.csv."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
D = RES / "dl"
ROWS = [  # group, label, file, reference label (None = reference row)
    ("Bagging", "MLP, 20 seeds", "W_mlp_S2_w8_seed20", None),
    ("Bagging", "MLP, 20 bootstraps", "W_mlp_S2_w8_bag20", "MLP, 20 seeds"),
    ("Bagging", "MLP-1024, 20 seeds", "W_mlp_S2_w8_h1024_seed20", None),
    ("Bagging", "MLP-1024, 20 bootstraps", "W_mlp_S2_w8_h1024_bag20", "MLP-1024, 20 seeds"),
    ("Boosting", "Ridge", "bench_ridge_S2_w8", None),
    ("Boosting", "Ridge, then MLP", "boost_ridge+mlp", "Ridge"),
    ("Boosting", "Ridge, then MLP-1024", "boost_ridge+mlp1024", "Ridge"),
    ("Boosting", "Ridge, then CNN-TF", "boost_ridge+cnntf", "Ridge"),
    ("Blending", "Bagged MLP + v0", "bag_mlp+v0", "MLP, 20 bootstraps"),
]


def load(f):
    s = pd.read_parquet(D / f"ic_{f}.parquet")
    s = s["ic"] if "ic" in s else s.iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s.loc["2006-01-01":"2015-12-31"].dropna()


def boot(x, seed):
    b = politis_white_block_length(x[:, None])
    return x[stationary_bootstrap_indices(len(x), b, 10000, np.random.default_rng(seed))].mean(1)


ics = {lab: load(f) for _, lab, f, _ in ROWS}
rows = []
for g, lab, f, ref in ROWS:
    x = ics[lab]
    lo, hi = np.quantile(boot(x.to_numpy(), 0), [0.025, 0.975])
    p = np.nan
    if ref:
        d = (x - ics[ref]).dropna().to_numpy()
        r = boot(d, 1) - d.mean()
        p = (1 + (r >= d.mean()).sum()) / (1 + len(r))
    rows.append(dict(group=g, model=lab, reference=ref, ic=x.mean(), lo=lo, hi=hi, p_vs_reference=p))
tab = pd.DataFrame(rows)
tab.to_csv(D / "ensemble_table.csv", index=False)
print(tab.round(4).to_string())
v0 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
v0.index = pd.to_datetime(v0.index)
v0 = v0.loc["2006-01-01":"2015-12-31"].mean()

fig, ax = plt.subplots(figsize=(78 * MM, 56 * MM), layout="constrained")
y, prev, ticks = 0, None, []
for _, r in tab.iterrows():
    if prev is not None and r.group != prev:
        y += 0.6
    prev = r.group
    isref = pd.isna(r.reference)
    col = GRAY if isref else (ORANGE if r.model == "MLP, 20 bootstraps" else NAVY)
    ax.errorbar(r.ic * 100, y, xerr=[[(r.ic - r.lo) * 100], [(r.hi - r.ic) * 100]], fmt="o", ms=3.2, color=col,
                mfc="white" if isref else col, elinewidth=1.0, capsize=1.6)
    if not isref:
        pv = r.p_vs_reference
        ax.text(4.2, y, f"$p$ = {pv:.2f}" if pv >= 0.1 else f"$p$ = {pv:.3f}", fontsize=6, va="center",
                color=ORANGE if pv < 0.05 else GRAY)
    ticks.append(y)
    y += 1
ax.axvline(v0 * 100, color=GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(v0 * 100 - 0.05, -0.9, "v0", color=GRAY, fontsize=6.5, ha="right", va="center")
ax.axvline(0, color="black", lw=0.5)
ax.set_yticks(ticks, tab.model)
ax.set_ylim(y - 0.3, -1.4)
ax.set_xlim(-0.2, 5.1)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
ax.tick_params(axis="y", labelsize=6.4)
save(fig, "fig_ensembles")
