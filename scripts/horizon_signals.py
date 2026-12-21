"""Signals trained on other label horizons, for the holding-period study of the portfolio stage.

For H in (1, 3, 5, 10, 20): label = FF5 residual return from the close of t+1 to the close of t+1+H (lag 1),
standardised within the universe. Ridge and random-feature ridge (the adopted v2 settings: set S2, 8-year window,
annual refits) are trained on that label with an embargo of 1+H days, so every training label is known before the
first decision day. Reported: the IC with the own-horizon label and with the 5-day main label. Signals are saved as
``results/signals/h{H}_{model}.parquet`` (dates x tickers, z-scored in the universe).

    python horizon_signals.py
"""
import numpy as np
import pandas as pd
import torch

from eqdl.alpha import Fold, build_alpha_panel, ic_series
from eqdl.alpha.walkforward import ridge_fit_predict, stack
from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import bootstrap_test
from run_benchmarks import cols_by_year, rf_ridge

RES = JIAHENG_DIR / "results"
HORIZONS = (1, 3, 5, 10, 20)


def folds_for(dates, embargo, train_years=8):
    out = []
    for y in range(2006, 2016):
        test = np.flatnonzero((dates >= f"{y}-01-01") & (dates <= min(pd.Timestamp(f"{y}-12-31"),
                                                                       pd.Timestamp("2015-12-21"))))
        lo = int(dates.searchsorted(pd.Timestamp(f"{y - train_years}-01-01")))
        train = np.arange(lo, test[0] - embargo)
        assert train.max() + embargo < test[0]
        out.append(Fold(y, train, test))
    return out


def standardise(y, mask):
    y = np.where(mask, y, np.nan)
    mu = np.nanmean(y, 1, keepdims=True)
    sd = np.nanstd(y, 1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (y - mu) / sd
    return np.nan_to_num(z).astype(np.float32), y


def main():
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    ds = build_dataset()
    cols = cols_by_year("S2", p.names)
    fits = {"ridge": lambda a, b, c: ridge_fit_predict(a, b, c, 0.1),
            "rfridge": lambda a, b, c: rf_ridge(a, b, c, 8192, 1.0)}
    rows = []
    for H in HORIZONS:
        yz, yraw = standardise(ds.labels(1, H).reindex(index=p.dates, columns=p.tickers).to_numpy(np.float32),
                               p.mask)
        folds = folds_for(p.dates, 1 + H)
        test = np.concatenate([f.test for f in folds])
        for name, fn in fits.items():
            out = np.full(p.mask.shape, np.nan, np.float32)
            for f in folds:
                Xtr, ytr, _ = stack(p.X, yz, p.mask, f.train, cols[f.year])
                Xte, _, idx = stack(p.X, yz, p.mask, f.test, cols[f.year], need_label=False)
                out[idx[:, 0], idx[:, 1]] = fn(Xtr, ytr, Xte)
                torch.cuda.empty_cache()
            own = ic_series(np.nan_to_num(out), np.nan_to_num(yraw), p.mask, p.dates, test, device="cpu")
            main5 = ic_series(np.nan_to_num(out), p.y, p.mask, p.dates, test, device="cpu")
            r1, r2 = bootstrap_test(own, n_boot=2000, seed=0), bootstrap_test(main5, n_boot=2000, seed=0)
            rows.append({"horizon": H, "model": name, "ic_own": r1.estimate, "ic_own_lo": r1.ci[0],
                         "ic_own_hi": r1.ci[1], "ic_main5": r2.estimate, "ic_main5_p": r2.p_value})
            print(rows[-1], flush=True)
            z = np.where(p.mask, out, np.nan)
            z = (z - np.nanmean(z, 1, keepdims=True)) / np.nanstd(z, 1, keepdims=True)
            pd.DataFrame(z[test], index=p.dates[test], columns=p.tickers).astype("float32").to_parquet(
                RES / "signals" / f"h{H}_{name}.parquet")
    pd.DataFrame(rows).to_csv(RES / "diagnostics" / "horizon_signals.csv", index=False)


if __name__ == "__main__":
    main()
