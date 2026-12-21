"""How fast does the feature-return relation go stale? IC of a frozen model against the gap to its training data.

Ridge is fitted on a 3-year window ending in year y (the last LABEL_END days before 1 January of y+1 are dropped),
then frozen and scored on every later calendar year y+k up to 2015 (the holdout 2016-2020 is not used). Two
feature sets: the 21 baseline features and the full 305-feature pool. The mean daily rank IC is averaged over all
(y, k) pairs with the same gap k. A stationary relation gives a flat profile, a drifting one a declining profile.
Output: ``results/diagnostics/signal_decay.csv``.

    python signal_decay.py
"""
import numpy as np
import pandas as pd

from eqdl.alpha import build_alpha_panel, ic_series
from eqdl.alpha.walkforward import LABEL_END, ridge_fit_predict, stack
from eqdl.paths import JIAHENG_DIR

TRAIN_YEARS = 3
LAST_TEST_YEAR = 2015


def main():
    p = build_alpha_panel()
    X, yz, mask = np.asarray(p.X), np.asarray(p.y_z), np.asarray(p.mask)
    years = p.dates.year
    first = years[np.flatnonzero(mask.any(1))[0]] + 1           # first full calendar year with a universe
    sets = {"baseline 21": np.flatnonzero(np.array(p.source) == "baseline"), "full pool 305": np.arange(X.shape[2])}
    lams = {"baseline 21": 0.1, "full pool 305": 1.0}
    rows = []
    for name, cols in sets.items():
        for y in range(first + TRAIN_YEARS - 1, LAST_TEST_YEAR):
            tr_days = np.flatnonzero((years >= y - TRAIN_YEARS + 1) & (years <= y))
            tr_days = tr_days[: len(tr_days) - LABEL_END]
            Xtr, ytr, _ = stack(X, yz, mask, tr_days, cols)
            Xtr = np.nan_to_num(Xtr)
            for ty in range(y + 1, LAST_TEST_YEAR + 1):
                te_days = np.flatnonzero(years == ty)
                Xte, _, idx = stack(X, yz, mask, te_days, cols, need_label=False)
                sc = np.full(mask.shape, np.nan, dtype=np.float32)
                sc[idx[:, 0], idx[:, 1]] = ridge_fit_predict(Xtr, ytr, np.nan_to_num(Xte), lams[name])
                ic = ic_series(sc, p.y, mask, p.dates, te_days)
                rows.append({"features": name, "train_end": y, "test_year": ty, "gap": ty - y, "ic": ic.mean()})
            print(name, y, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(JIAHENG_DIR / "results" / "diagnostics" / "signal_decay.csv", index=False)
    g = df.groupby(["features", "gap"]).ic.agg(["mean", "std", "count"])
    g["se"] = g["std"] / np.sqrt(g["count"])
    print(g.round(4).to_string())


if __name__ == "__main__":
    main()
