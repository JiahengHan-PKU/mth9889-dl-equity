"""Complexity curve of random-feature ridge (Kelly, Malamud and Zhou, "The virtue of complexity"): dev IC against
the number of random features, with the ridge penalty fixed on a grid (no tuning), 8-year refit window, set S2.

    python rf_curve.py
"""
import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series
from eqdl.paths import JIAHENG_DIR
from run_benchmarks import cols_by_year, rf_ridge, run

WIDTHS = (64, 256, 1024, 4096, 8192)
LAMS = (0.01, 0.1, 1.0, 10.0)


def main():
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    cols = cols_by_year("S2", p.names)
    dev = annual_folds(p.dates, "2006-01-01", "2015-12-21", train_years=8)
    test = np.concatenate([f.test for f in dev])
    rows = []
    out = JIAHENG_DIR / "results" / "modules" / "rf_curve.csv"
    for w in WIDTHS:
        for lam in LAMS:
            ics = [ic_series(run(p, dev, cols, lambda a, b, c: rf_ridge(a, b, c, w, lam, seed=s)), p.y, p.mask,
                             p.dates, test).mean() for s in range(3)]
            rows.append({"width": w, "lam": lam, "dev_ic": float(np.mean(ics)), "ic_sd_seeds": float(np.std(ics))})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
