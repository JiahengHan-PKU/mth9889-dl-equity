"""Feature selection rules inside the corrected baseline, development period 2006 to 2015.
(a) mean daily rank IC with 95% stationary block bootstrap intervals, ridge and XGBoost.
(b) number of selected features per refit year.
Also writes the appendix table (IC, interval, p-values, set size) to results/factors/selection_table.csv."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "factors"
ic = pd.read_parquet(RES / "set_ic.parquet")
summ = pd.read_csv(RES / "summary.csv").set_index(["set", "model"])
sets = json.load(open(RES / "sets.json"))
RULES = [("S0", "S0 baseline features"), ("S1", "S1 all"), ("S2", "S2 significance"), ("S3a", "S3 tournament"),
         ("S4", "S4 stability")]
MODELS = [("ridge", "Ridge", NAVY), ("xgb", "XGBoost", ORANGE)]

rows = []
for key, name in RULES:
    for m, mname, _ in MODELS:
        x = ic[f"{key}|{m}"].to_numpy()
        x = x[np.isfinite(x)]
        b = politis_white_block_length(x[:, None])
        idx = stationary_bootstrap_indices(len(x), b, 10000, np.random.default_rng(0))
        reps = x[idx].mean(1)
        lo, hi = np.quantile(reps, [0.025, 0.975])
        s = summ.loc[(key, m)]
        rows.append(dict(rule=name, key=key, model=mname, ic=x.mean(), lo=lo, hi=hi, n=s.n_features,
                         p_vs_s0=s.p_vs_S0, p_s2_better=s.p_leader_better))
tab = pd.DataFrame(rows)
tab.to_csv(RES / "selection_table.csv", index=False)
print(tab.round(4).to_string())

fig, (a, b) = plt.subplots(1, 2, figsize=(140 * MM, 37 * MM), layout="constrained",
                           gridspec_kw={"width_ratios": [1.0, 1.2]})
for k, (key, name) in enumerate(RULES):
    for j, (m, mname, col) in enumerate(MODELS):
        r = tab[(tab.key == key) & (tab.model == mname)].iloc[0]
        y = k + (j - 0.5) * 0.3
        a.errorbar(r.ic * 100, y, xerr=[[(r.ic - r.lo) * 100], [(r.hi - r.ic) * 100]], fmt="o", ms=3.2, color=col,
                   elinewidth=1.2, capsize=1.8, label=mname if k == 0 else None)
a.axvline(0, color="black", lw=0.5)
a.set_yticks(range(len(RULES)), [n for _, n in RULES])
a.invert_yaxis()
a.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
a.legend(loc="upper right", fontsize=6.3, frameon=False, handletextpad=0.3, borderaxespad=0.2)
a.set_xlim(-0.9, 6.0)
a.set_xticks([0, 1, 2, 3])
a.set_title("(a) Forecast skill by selection rule")

full = json.load(open(RES / "sets_holdout.json"))
style = {"S0": (GRAY, (0, (3, 2))), "S1": (GRAY, "-"), "S2": (ORANGE, "-"), "S3a": (NAVY, "-"), "S4": (NAVY, (0, (1, 1.5)))}
for key, name in RULES:
    ys = sorted(int(y) for y in full[key])
    n = [len(full[key][str(y)]) for y in ys]
    col, ls = style[key]
    b.plot(ys, n, color=col, ls=ls, lw=1.2, marker="o", ms=2.2, label=name)
b.set_yscale("symlog", linthresh=1, linscale=0.4)
b.set_yticks([0, 1, 3, 10, 30, 100, 300], ["0", "1", "3", "10", "30", "100", "300"])
b.minorticks_off()
b.set_ylim(-0.3, 700)
for x in (2005.5, 2015.5):
    b.axvline(x, color="black", lw=0.6, ls=(0, (3, 2)))
for x, t in ((2004, "tuning"), (2010.5, "development"), (2018, "holdout")):
    b.text(x, 520, t, ha="center", va="center", fontsize=6, color=GRAY)
b.set_xticks([2003, 2006, 2009, 2012, 2015, 2018])
b.set_xlim(2002.5, 2020.5)
b.set_ylabel("Selected features")
b.set_xlabel("Refit year")
b.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.2, frameon=False)
b.set_title("(b) Size of the selected set")
save(fig, "fig_selection")
