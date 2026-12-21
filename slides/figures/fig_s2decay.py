"""Why the S2 set shrinks: significance of all 305 features on each refit year's 5-year training window, 2003-2020
(from scripts/feature_significance.py). (a) distribution of |t| of the mean daily IC across features, median,
interquartile range, 90th percentile and maximum. (b) number of features with bootstrap p < 0.05 and p < 0.01 and the
S2 count (Benjamini-Hochberg, q = 0.10), against the count expected by chance at p < 0.05."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "factors"
d = pd.read_csv(RES / "feature_significance.csv")
d["at"] = d.t.abs()
g = d.groupby("year")
yrs = np.array(sorted(d.year.unique()))
q = g.at.quantile([0.25, 0.5, 0.75, 0.9]).unstack()
mx = g.at.max()
n05, n01, s2 = (g.p.apply(lambda x: (x < 0.05).sum()), g.p.apply(lambda x: (x < 0.01).sum()), g.s2.sum())
nf = d.name.nunique()

fig, ax = plt.subplots(1, 2, figsize=(124 * MM, 38 * MM), layout="constrained")
for a in ax:
    a.axvspan(2015.5, yrs.max() + 0.5, color=LIGHT, alpha=0.6, lw=0, zorder=0)
    a.set_xlim(yrs.min() - 0.5, yrs.max() + 0.5)
    a.set_xticks(yrs[::3])
    a.set_xlabel("Refit year (training window ends the year before)", fontsize=6.3)
a = ax[0]
a.fill_between(yrs, q[0.25], q[0.75], color=NAVY, alpha=0.25, lw=0, label="interquartile range")
a.plot(yrs, q[0.5], color=NAVY, lw=1.2, marker="o", ms=2.4, label="median")
a.plot(yrs, q[0.9], color=ORANGE, lw=1, marker="s", ms=2.2, label="90th percentile")
a.plot(yrs, mx, color=GRAY, lw=0.8, ls=(0, (3, 2)), label="maximum")
a.axhline(1.96, color="black", lw=0.6, ls=(0, (1, 1.5)))
a.set_ylim(0, 10.5)
a.set_ylabel(r"$|t|$ of mean daily IC")
a.legend(frameon=False, fontsize=5.6, loc="upper right", borderaxespad=0.2, handlelength=1.5)
a.set_title(f"(a) Significance of all {nf} features", fontsize=7, loc="left")
a = ax[1]
a.plot(yrs, n05, color=NAVY, lw=1.1, marker="o", ms=2.4, label="$p < 0.05$")
a.plot(yrs, n01, color=NAVY, lw=0.9, ls=(0, (3, 2)), marker="o", ms=2.2, mfc="white", label="$p < 0.01$")
a.plot(yrs, s2, color=ORANGE, lw=1.3, marker="s", ms=2.6, label="S2 (BH, $q = 0.10$)")
a.axhline(0.05 * nf, color=GRAY, lw=0.7, ls=(0, (1, 1.5)))
a.text(yrs.min() - 0.2, 0.05 * nf + 3, "chance at $p < 0.05$", fontsize=5.6, color=GRAY, va="bottom")
a.set_ylim(0, 215)
a.set_ylabel("Number of features")
a.legend(frameon=False, fontsize=5.6, loc="upper right", borderaxespad=0.2, handlelength=1.6)
a.set_title("(b) Features that pass", fontsize=7, loc="left")
save(fig, "fig_s2decay")
print(pd.DataFrame({"median": q[0.5], "q90": q[0.9], "max": mx, "p05": n05, "p01": n01, "S2": s2}).round(2).to_string())
