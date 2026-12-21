"""Holdout 2016-2020, step 1 (run once, Dec 20 after every design choice was frozen on 2003-2015).

(a) S2 feature selection for the refit years 2016-2020 with exactly the development rule (univariate significance,
    q = 0.10, on each year's 5-year training window only), written with the development years to
    results/factors/sets_holdout.json.
(b) Scores of the repaired baseline (rung R9, v0) on the holdout, same walk-forward as on the development period,
    written to results/dl/scores_H_v0.npy in the alpha-panel layout.
"""
import json
import sys

import numpy as np

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.alpha.selection import daily_feature_ic, univariate_significant
from eqdl.ladder import Context, build_signal, ladder
from eqdl.paths import JIAHENG_DIR
from v0_scores import to_panel

RES = JIAHENG_DIR / "results"
HOLD = ("2016-01-01", "2020-11-24")


def main(step):
    p = build_alpha_panel()
    if step in ("sets", "all"):
        X = np.asarray(p.X)
        names = np.array(p.names)
        sets = json.load(open(RES / "factors" / "sets.json"))
        for f in annual_folds(p.dates, HOLD[0], HOLD[1], 5):
            ic = daily_feature_ic(X, p.y_z, p.mask, f.train, np.arange(len(names)))
            s2, *_ = univariate_significant(ic, q=0.10, seed=f.year)
            assert p.dates[f.train].max() < p.dates[f.test].min()
            sets["S2"][str(f.year)] = [names[c] for c in s2]
            print(f.year, "S2", len(s2), "train", p.dates[f.train][[0, -1]].date, flush=True)
        json.dump(sets, open(RES / "factors" / "sets_holdout.json", "w"), indent=1)
    if step in ("v0", "all"):
        sig = build_signal(Context(), ladder()[9], *HOLD)
        sc = sig["scores"].iloc[sig["rows"]]
        np.save(RES / "dl" / "scores_H_v0.npy", to_panel(sc, p))
        print("v0 holdout rows", len(sc), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
