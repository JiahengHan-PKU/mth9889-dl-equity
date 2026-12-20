"""Truncation test of Hao's factor pool at daily frequency.

For each cut date, every raw daily array of the panel (prices, volume, dividends, residuals, factors) after the cut
is replaced by rows drawn at random from the whole sample with permuted columns. All families are recomputed and
every factor value dated on or before the cut is compared with the original computation. A causal factor gives
identical values. The scale-dependence flag of each family is taken from the original run, because its detector
looks at the last 1,100 days of the panel.

Output: ``results/lookahead_factor_pool.csv`` with one row per factor and cut (changed cells, passed).
"""
import json
import shutil
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.paths import DATA_INTERIM, JIAHENG_DIR, use_hao_modules

PANEL = DATA_INTERIM / "hao_panel" / "panel"
CUTS = ["2006-06-30", "2012-03-30"]


def _scrambled_panel(cut: str, seed: int):
    dst = DATA_INTERIM / f"hao_panel_cut_{cut}"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "panel").mkdir(parents=True)
    info = json.loads((PANEL / "meta.json").read_text())
    dates = pd.DatetimeIndex(info["dates"])
    after = np.flatnonzero(dates > pd.Timestamp(cut))
    rng = np.random.default_rng(seed)
    src = rng.integers(0, len(dates), size=len(after))
    for f in PANEL.glob("*.npy"):
        a = np.load(f)
        if a.ndim == 2 and f.stem != "ff":
            a[after] = a[src][:, rng.permutation(a.shape[1])]
        elif f.stem == "ff":
            a[after] = a[src]
        np.save(dst / "panel" / f.name, a)
    shutil.copy(PANEL / "meta.json", dst / "panel" / "meta.json")
    return dst, int(dates.searchsorted(pd.Timestamp(cut), side="right"))


def _family(name: str, cache_dir: str, dep: bool):
    use_hao_modules()
    import factors as hf
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        fam = hf.FAMILIES[name]
        P = hf._panel(cache_dir)
        out = fam.fn(P.view(raw=dep))
        T = len(P.dates)
        res = {}
        for k, df in out.items():
            v = np.asarray(df, dtype=np.float64)
            if v.shape[0] == len(P.week_pos) and v.shape[0] != T:
                d = np.full((T, v.shape[1]), np.nan)
                d[P.week_pos] = v
                v = d
            res[k] = v
        return name, res


def main():
    use_hao_modules()
    import factors as hf
    meta = pd.read_csv(DATA_INTERIM / "factor_pool" / "meta.csv")
    dep = meta.groupby("family")["scale_dependent"].first().to_dict()
    names = list(hf.FAMILIES)
    base = dict(Parallel(n_jobs=16)(delayed(_family)(n, str(PANEL.parent), dep[n]) for n in names))
    rows = []
    for i, cut in enumerate(CUTS):
        t0 = time.time()
        d, n_keep = _scrambled_panel(cut, seed=i)
        test = dict(Parallel(n_jobs=16)(delayed(_family)(n, str(d), dep[n]) for n in names))
        for fam in names:
            for k, v in base[fam].items():
                a, b = v[:n_keep], test[fam][k][:n_keep]
                same = (a == b) | (np.isnan(a) & np.isnan(b))
                rows.append({"factor": k, "family": fam, "cut": cut, "changed_cells": int((~same).sum()),
                             "cells": int(same.size), "passed": bool(same.all())})
        shutil.rmtree(d)
        print(f"cut {cut}: {sum(r['passed'] for r in rows if r['cut'] == cut)} / "
              f"{sum(1 for r in rows if r['cut'] == cut)} factors pass ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(JIAHENG_DIR / "results" / "lookahead_factor_pool.csv", index=False)
    bad = out[~out["passed"]]
    print(bad.groupby(["family", "factor"])["changed_cells"].max().sort_values(ascending=False).head(30))


if __name__ == "__main__":
    main()
