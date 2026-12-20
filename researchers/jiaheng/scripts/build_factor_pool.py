"""Compute Hao's raw factor pool at daily frequency, aligned to our daily panel.

Hao's family functions (``researchers/hao/factors.py``) are imported unchanged through ``use_hao_modules()``. Each
family is evaluated on the full daily panel. Hao keeps only the last day of each week. We keep every day. Families
that are themselves computed once a week are carried forward over the following days, which only uses values
known at each week's close. Hao's data hygiene is kept: values are dropped where the stock has no price, and
scale-dependent families are masked around split events.

Hao's daily panel cache is rebuilt under ``data/interim/hao_panel``. Nothing is written under ``researchers/hao``.

Output in ``data/interim/factor_pool/``:
    values.npy   float32 [F, T, N] on our calendar and tickers (memmap-able)
    meta.csv     one row per factor: name, family, category, reference, scale_dependent, lookback, frequency
    axes.npz     dates, tickers

Usage:
    python build_factor_pool.py [--n-jobs 16] [--check-cuts 2]
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.data import build_dataset
from eqdl.paths import DATA_INTERIM, DATA_RAW, JIAHENG_DIR, use_hao_modules

PANEL_DIR = DATA_INTERIM / "hao_panel"
OUT = DATA_INTERIM / "factor_pool"


def _family_daily(name: str, cache_dir: str):
    """Daily values of one of Hao's families (his ``run_family`` without the weekly sampling)."""
    use_hao_modules()
    import factors as hf
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        t0 = time.time()
        fam = hf.FAMILIES[name]
        P = hf._panel(cache_dir)
        dep = hf._detect_scale_dependence(fam, P)
        out = fam.fn(P.view(raw=dep))
        valid = P.valid.to_numpy()
        T = len(P.dates)
        if dep:
            split_recent = P.split_event.rolling(fam.lookback, min_periods=1).max().to_numpy() > 0
        res, freq = {}, "daily"
        for k, df in out.items():
            v = np.asarray(df, dtype=np.float64)
            if v.shape[0] == len(P.week_pos) and v.shape[0] != T:     # weekly family: carry forward to days
                freq = "weekly"
                d = np.full((T, v.shape[1]), np.nan)
                d[P.week_pos] = v
                v = pd.DataFrame(d).ffill(limit=4).to_numpy()
            v = np.where(np.isfinite(v), v, np.nan)
            v[~valid] = np.nan
            if dep:
                v[split_recent] = np.nan
            res[k] = v.astype(np.float32)
        return dict(family=name, values=res, scale_dependent=dep, frequency=freq, seconds=time.time() - t0,
                    dates=P.dates, tickers=P.tickers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()
    log_dir = JIAHENG_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(log_dir / "factor_pool.log"), logging.StreamHandler()])
    log = logging.getLogger("pool")
    use_hao_modules()
    import factors as hf

    hf.prepare_panel(DATA_RAW, PANEL_DIR.parent / PANEL_DIR.name)       # writes PANEL_DIR / 'panel'
    cache_dir = str(PANEL_DIR)
    names = list(hf.FAMILIES)
    log.info("computing %d families with %d workers", len(names), args.n_jobs)
    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, backend="loky")(delayed(_family_daily)(n, cache_dir) for n in names)
    log.info("families done in %.0fs", time.time() - t0)

    ds = build_dataset()
    dates, tickers = ds.panel.dates, ds.panel.prices["close"].columns
    reg = hf.registry_table().set_index("name")
    rows, F = [], sum(len(r["values"]) for r in results)
    OUT.mkdir(parents=True, exist_ok=True)
    cube = np.lib.format.open_memmap(OUT / "values.npy", mode="w+", dtype=np.float32,
                                     shape=(F, len(dates), len(tickers)))
    i = 0
    for r in results:
        src_dates, src_tickers = pd.DatetimeIndex(r["dates"]), pd.Index(r["tickers"])
        ri = src_dates.get_indexer(dates)
        ci = src_tickers.get_indexer(tickers)
        for k, v in r["values"].items():
            out = np.full((len(dates), len(tickers)), np.nan, dtype=np.float32)
            ok_r, ok_c = ri >= 0, ci >= 0
            out[np.ix_(ok_r, ok_c)] = v[np.ix_(ri[ok_r], ci[ok_c])]
            cube[i] = out
            meta = reg.loc[k] if k in reg.index else pd.Series(dtype=object)
            rows.append({"name": k, "family": r["family"], "category": meta.get("category", ""),
                         "reference": meta.get("reference", ""), "scale_dependent": r["scale_dependent"],
                         "frequency": r["frequency"], "seconds": round(r["seconds"], 1)})
            i += 1
    cube.flush()
    pd.DataFrame(rows).to_csv(OUT / "meta.csv", index=False)
    np.savez(OUT / "axes.npz", dates=np.asarray(dates, dtype="datetime64[ns]"), tickers=np.asarray(tickers, dtype=str))
    log.info("wrote %d factors x %d days x %d tickers to %s", F, len(dates), len(tickers), OUT)


if __name__ == "__main__":
    main()
