"""Training targets for deep models on the ridge residual (two-stage boosting: ridge first, then a network).

For every fold of the tuning walk-forward (validate 2003-2005, 4-year windows) and of the development walk-forward
(2006-2015, 8-year windows) ridge (lambda = 0.1, the frozen benchmark) is fitted on the fold's training rows of
factor set S2. Its in-sample residual (standardised label minus fitted value) on those rows becomes the training
label of the network, written to ``results/dl/boost/resid_<tune|dev>_<year>.npy`` as [T, N] (0 elsewhere). The
labels of test days are never used. ``run_dl.py --target-file`` reads them, and ``blend.py`` then combines ridge
with the residual network, the weight chosen on the tuning years.

    python boost_targets.py
"""
import numpy as np

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.alpha.walkforward import stack
from eqdl.paths import JIAHENG_DIR
from residual_nonlinearity import ridge_both
from run_benchmarks import cols_by_year

OUT = JIAHENG_DIR / "results" / "dl" / "boost"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    cols = cols_by_year("S2", p.names)
    runs = {"tune": annual_folds(p.dates, "2003-01-01", "2005-12-31", train_years=4),
            "dev": annual_folds(p.dates, "2006-01-01", "2015-12-21", train_years=8)}
    for kind, folds in runs.items():
        for f in folds:
            Xtr, ytr, idx = stack(p.X, p.y_z, p.mask, f.train, cols[f.year])
            fit, _ = ridge_both(Xtr, ytr, Xtr[:1], lam=0.1)
            r = np.zeros(p.mask.shape, np.float32)
            r[idx[:, 0], idx[:, 1]] = ytr - fit
            np.save(OUT / f"resid_{kind}_{f.year}.npy", r)
            print(kind, f.year, "train rows", len(ytr), "R2 in sample %.4f" % (1 - np.var(ytr - fit) / np.var(ytr)),
                  flush=True)


if __name__ == "__main__":
    main()
