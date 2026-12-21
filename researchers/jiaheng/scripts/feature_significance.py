"""Significance of every feature on each refit year's 5-year training window, 2003 to 2020.

Recomputes exactly the inputs of the S2 rule (``univariate_significant``, q = 0.10, same seed per year) and keeps,
for each of the 305 features, the mean daily IC, its stationary-bootstrap standard error, the t-statistic and the
bootstrap p-value. Checks that the Benjamini-Hochberg count equals the stored S2 set of every year.

Output: results/factors/feature_significance.csv (year, name, ic, se, t, p, s2).

Usage:
    python feature_significance.py
"""
import json

import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.alpha.selection import _boot_means, daily_feature_ic, univariate_significant
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "factors"


def main():
    p = build_alpha_panel()
    X = np.asarray(p.X)
    names = np.array(p.names)
    cols = np.arange(len(names))
    stored = json.load(open(RES / "sets_holdout.json"))["S2"]
    rows = []
    for f in annual_folds(p.dates, "2003-01-01", "2020-11-24", 5):
        ic = daily_feature_ic(X, p.y_z, p.mask, f.train, cols)
        sel, _, pv, rep = univariate_significant(ic, q=0.10, seed=f.year)
        m = np.nanmean(ic, 0)
        se = rep.std(0)
        n_stored = len(stored[str(f.year)])
        print(f.year, "train", p.dates[f.train][[0, -1]].date, "S2", len(sel), "stored", n_stored, flush=True)
        assert len(sel) == n_stored
        s2 = np.zeros(len(names), bool)
        s2[sel] = True
        rows.append(pd.DataFrame({"year": f.year, "name": names, "ic": m, "se": se, "t": m / se, "p": pv, "s2": s2}))
    pd.concat(rows).to_csv(RES / "feature_significance.csv", index=False)


if __name__ == "__main__":
    main()
