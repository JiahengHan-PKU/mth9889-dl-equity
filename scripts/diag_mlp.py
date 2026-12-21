"""Why capacity does not help: diagnostics of the MLP family against ridge on the development period 2006 to 2015,
all on S2 with the 8-year window. Uses saved out-of-sample scores only (no retraining).

1. Daily cross-sectional rank correlation between the scores of ridge, MLP-32, MLP-512 and MLP-1024.
2. Nonlinear part: each day the rank score of a network is regressed on the rank score of ridge across stocks, and
   the residual's rank IC with the label is the IC that ridge cannot explain (and the reverse).
3. IC by year with the number of S2 features.
Output: results/dl/diag/*.csv
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from eqdl.alpha import build_alpha_panel
from eqdl.paths import JIAHENG_DIR

D = JIAHENG_DIR / "results" / "dl"
OUT = D / "diag"
MODELS = {"Ridge": "bench_ridge_S2_w8", "MLP-32": "W_mlp_S2_w8_seed20", "MLP-512": "W_mlp_S2_w8_h512_seed20",
          "MLP-1024": "W_mlp_S2_w8_h1024_seed20", "Bagged MLP": "W_mlp_S2_w8_bag20"}


def crank(a):
    """Centred, unit-norm cross-sectional ranks of a 1-D array."""
    r = rankdata(a)
    r = r - r.mean()
    return r / np.sqrt((r ** 2).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_alpha_panel()
    dates = pd.DatetimeIndex(p.dates)
    days = np.nonzero((dates >= "2006-01-01") & (dates <= "2015-12-31"))[0]
    S = {k: np.load(D / f"scores_{f}.npy") for k, f in MODELS.items()}
    y, mask = np.asarray(p.y), np.asarray(p.mask)
    names = list(MODELS)
    rows_c, rows_r = [], []
    for d in days:
        m = mask[d] & np.isfinite(y[d])
        for k in names:
            m &= np.isfinite(S[k][d]) & (S[k][d] != 0)
        if m.sum() < 20:
            continue
        ly = crank(y[d][m])
        R = {k: crank(S[k][d][m]) for k in names}
        rc = {"date": dates[d]}
        for i, a in enumerate(names):
            rc[f"ic_{a}"] = R[a] @ ly
            for b in names[i + 1:]:
                rc[f"{a}|{b}"] = R[a] @ R[b]
        rows_c.append(rc)
        rr = {"date": dates[d]}
        for a in names[1:]:
            beta = R[a] @ R["Ridge"]
            res = R[a] - beta * R["Ridge"]
            rr[f"{a} beyond ridge"] = res @ ly / max(np.sqrt(res @ res), 1e-12)
            res2 = R["Ridge"] - beta * R[a]
            rr[f"ridge beyond {a}"] = res2 @ ly / max(np.sqrt(res2 @ res2), 1e-12)
        rows_r.append(rr)
    C = pd.DataFrame(rows_c).set_index("date")
    Rr = pd.DataFrame(rows_r).set_index("date")
    C.to_parquet(OUT / "daily_corr_ic.parquet")
    Rr.to_parquet(OUT / "daily_residual_ic.parquet")
    print("mean daily rank correlations / IC (common days):")
    print(C.mean().round(4).to_string())
    print("residual IC:")
    print(Rr.mean().round(4).to_string())
    sets = json.load(open(JIAHENG_DIR / "results" / "factors" / "sets.json"))["S2"]
    yr = C[[c for c in C if c.startswith("ic_")]].groupby(C.index.year).mean()
    yr["n_features"] = [len(sets[str(y)]) for y in yr.index]
    yr["corr Ridge|MLP-32"] = C["Ridge|MLP-32"].groupby(C.index.year).mean()
    yr["corr MLP-32|MLP-1024"] = C["MLP-32|MLP-1024"].groupby(C.index.year).mean()
    yr.to_csv(OUT / "by_year.csv")
    print(yr.round(4).to_string())


if __name__ == "__main__":
    main()
