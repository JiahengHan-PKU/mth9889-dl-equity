"""Placebo test of the whole alpha pipeline with the adopted ridge (S2, 8-year window, annual refit).

In every training window the labels are shuffled across stocks within each day, which keeps their daily
distribution but breaks the link to the features. The walk-forward is then run as usual and scored against the
true labels. If the pipeline leaks nothing, the placebo dev IC is centred on zero, and the real IC (0.0270) should
lie far in its right tail. Output: ``results/diagnostics/placebo_ridge.csv``.

    python placebo_ridge.py --n 200
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series
from eqdl.alpha.walkforward import ridge_fit_predict, stack
from eqdl.paths import JIAHENG_DIR
from run_benchmarks import DEV, cols_by_year


def shuffled(y, mask, seed):
    rng = np.random.default_rng(seed)
    out = y.copy()
    for t in range(y.shape[0]):
        ok = np.flatnonzero(mask[t] & np.isfinite(y[t]))
        out[t, ok] = y[t, rng.permutation(ok)]
    return out


def one_run(p, folds, cols, lam, seed, test):
    yz = p.y_z if seed < 0 else shuffled(p.y_z, p.mask, seed)
    T, N = p.mask.shape
    sc = np.full((T, N), np.nan, dtype=np.float32)
    for f in folds:
        Xtr, ytr, _ = stack(p.X, yz, p.mask, f.train, cols[f.year])
        Xte, _, idx = stack(p.X, yz, p.mask, f.test, cols[f.year], need_label=False)
        sc[idx[:, 0], idx[:, 1]] = ridge_fit_predict(Xtr, ytr, Xte, lam)
    return seed, ic_series(sc, p.y, p.mask, p.dates, test).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    p = build_alpha_panel()
    p.X, p.y_z, p.mask = np.asarray(p.X), np.asarray(p.y_z), np.asarray(p.mask)
    cols = cols_by_year("S2", p.names)
    import json
    lam = json.load(open(JIAHENG_DIR / "results" / "dl" / "bench_ridge_S2_w8.json"))["hparams"]["lam"]
    dev = annual_folds(p.dates, DEV[0], DEV[1], train_years=8)
    test = np.concatenate([f.test for f in dev])
    res = [one_run(p, dev, cols, lam, -1, test)]       # real labels first, also initialises CUDA before threading
    res += Parallel(n_jobs=args.jobs, prefer="threads")(
        delayed(one_run)(p, dev, cols, lam, s, test) for s in range(args.n))
    df = pd.DataFrame(res, columns=["seed", "dev_ic"])
    real = df[df.seed < 0].dev_ic.iloc[0]
    null = df[df.seed >= 0].dev_ic
    df.to_csv(JIAHENG_DIR / "results" / "diagnostics" / "placebo_ridge.csv", index=False)
    print(f"real {real:.4f}  placebo mean {null.mean():.4f} sd {null.std():.4f} max {null.max():.4f} "
          f"p {(1 + (null >= real).sum()) / (1 + len(null)):.4f}")


if __name__ == "__main__":
    main()
