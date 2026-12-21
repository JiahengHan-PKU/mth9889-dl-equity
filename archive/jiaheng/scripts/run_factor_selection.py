"""Phase 2: rolling factor selection (S0 to S4) and the fast evaluation of every feature set.

For every refit year from 2003 to 2015 (2003-2005 are used later for the deep-model tuning folds, 2006-2015 are
the development years) each rule selects features from that year's 5-year training window only. The sets are then
evaluated out of sample with ridge and XGBoost on the annual walk-forward over the development period.

Outputs in ``results/factors/``: selected sets per year (json), selection paths (csv), set-level IC series
(parquet), and a summary with paired tests against S0 and against the leader.
"""
import json
import logging
import time

import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series, walk_forward_scores
from eqdl.alpha.selection import (clustered_stability, daily_feature_ic, forward_stepwise, tournament_greedy,
                                  univariate_significant)
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import paired_bootstrap_test

OUT = JIAHENG_DIR / "results" / "factors"
DEV = ("2006-01-01", "2015-12-21")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(JIAHENG_DIR / "logs" / "factor_selection.log"),
                                  logging.StreamHandler()])
    log = logging.getLogger("sel")
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    names = np.array(p.names)
    allcols = np.arange(len(names))
    folds = annual_folds(p.dates, "2003-01-01", DEV[1], 5)
    sets = {k: {} for k in ("S0", "S1", "S2", "S3a", "S3b", "S4")}
    paths = []
    for f in folds:
        t0 = time.time()
        sets["S0"][f.year] = list(range(21))
        sets["S1"][f.year] = list(allcols)
        ic = daily_feature_ic(p.X, p.y_z, p.mask, f.train, allcols)
        s2, signs, pv, rep = univariate_significant(ic, q=0.10, seed=f.year)
        sets["S2"][f.year] = [int(c) for c in s2]
        if len(s2):
            s3a, path_a = tournament_greedy(p, f.train, s2, rep[:, s2], signs[s2])
            s3b, path_b = forward_stepwise(p, f.train, s2)
        else:
            s3a, path_a, s3b, path_b = [], [], [], []
        sets["S3a"][f.year], sets["S3b"][f.year] = s3a, s3b
        for r in path_a:
            paths.append(dict(r, rule="S3a", year=f.year, name=names[r["feature"]]))
        for i, r in enumerate(path_b):
            paths.append(dict(r, rule="S3b", year=f.year, step=i + 1, name=names[r["feature"]]))
        s4, f_l, f_x, labels = clustered_stability(p, f.train, allcols, seed=f.year)
        sets["S4"][f.year] = s4
        pd.DataFrame({"name": names, "uni_ic": np.nanmean(ic, 0), "uni_p": pv, "lasso_freq": f_l,
                      "xgb_freq": f_x, "cluster": labels}).to_csv(OUT / f"features_{f.year}.csv", index=False)
        log.info("year %d: S2 %d, S3a %d, S3b %d, S4 %d (%.0fs)", f.year, len(s2), len(s3a), len(s3b), len(s4),
                 time.time() - t0)
        json.dump({k: {str(y): [names[c] for c in v] for y, v in d.items()} for k, d in sets.items()},
                  open(OUT / "sets.json", "w"), indent=1)
        pd.DataFrame(paths).to_csv(OUT / "selection_paths.csv", index=False)

    dev_folds = [f for f in folds if f.year >= 2006]
    test = np.concatenate([f.test for f in dev_folds])
    ics, rows = {}, []
    for k, d in sets.items():
        for model in ("ridge", "xgb"):
            cols = {y: np.array(v if len(v) else [0]) for y, v in d.items()}
            sc = walk_forward_scores(p, dev_folds, cols, model)
            ic = ic_series(sc, p.y, p.mask, p.dates, test)
            ics[f"{k}|{model}"] = ic
            rows.append({"set": k, "model": model, "ic": ic.mean(),
                         "n_features": np.mean([len(d[f.year]) for f in dev_folds])})
            log.info("%s %s IC %.4f", k, model, ic.mean())
    pd.DataFrame(ics).to_parquet(OUT / "set_ic.parquet")
    summ = pd.DataFrame(rows)
    tests = []
    for model in ("ridge", "xgb"):
        sub = summ[summ.model == model]
        leader = sub.loc[sub.ic.idxmax(), "set"]
        for k in sub.set:
            a, b0, bl = ics[f"{k}|{model}"], ics[f"S0|{model}"], ics[f"{leader}|{model}"]
            t0 = paired_bootstrap_test(a, b0, "mean", alternative="greater", n_boot=10000) if k != "S0" else None
            tl = paired_bootstrap_test(bl, a, "mean", alternative="greater", n_boot=10000) if k != leader else None
            tests.append({"set": k, "model": model, "leader": leader,
                          "diff_vs_S0": t0.estimate if t0 else 0.0, "p_vs_S0": t0.p_value if t0 else np.nan,
                          "gap_to_leader": tl.estimate if tl else 0.0, "p_leader_better": tl.p_value if tl else np.nan})
    summ = summ.merge(pd.DataFrame(tests), on=["set", "model"])
    summ.to_csv(OUT / "summary.csv", index=False)
    log.info("\n%s", summ.round(4).to_string())


if __name__ == "__main__":
    main()
