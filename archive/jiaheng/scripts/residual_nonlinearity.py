"""Is there nonlinear signal left after ridge? Per fold, fit ridge, then fit LightGBM to the in-sample ridge
residual of the training rows, and score the test days with the residual model alone and with ridge plus it.

    python residual_nonlinearity.py
"""
import numpy as np
import pandas as pd
import torch

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series
from eqdl.alpha.walkforward import stack
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import bootstrap_test, paired_bootstrap_test
from run_benchmarks import cols_by_year, lgb_fit


def ridge_both(Xtr, ytr, Xte, lam=0.1):
    A = torch.as_tensor(Xtr, dtype=torch.float64)
    b = torch.as_tensor(ytr, dtype=torch.float64)
    mu, bm = A.mean(0), b.mean()
    A = A - mu
    w = torch.linalg.solve(A.T @ A + lam * len(A) * torch.eye(A.shape[1], dtype=torch.float64), A.T @ (b - bm))
    return (A @ w + bm).numpy(), ((torch.as_tensor(Xte, dtype=torch.float64) - mu) @ w + bm).numpy()


def main():
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    cols = cols_by_year("S2", p.names)
    dev = annual_folds(p.dates, "2006-01-01", "2015-12-21", train_years=8)
    test = np.concatenate([f.test for f in dev])
    T, N = p.mask.shape
    out = {k: np.full((T, N), np.nan, np.float32) for k in ("ridge", "resid_lgbm", "ridge_plus")}
    for f in dev:
        Xtr, ytr, _ = stack(p.X, p.y_z, p.mask, f.train, cols[f.year])
        Xte, _, idx = stack(p.X, p.y_z, p.mask, f.test, cols[f.year], need_label=False)
        fit, pr = ridge_both(Xtr, ytr, Xte)
        rl = lgb_fit(Xtr, ytr - fit, Xte, 31, 150)
        out["ridge"][idx[:, 0], idx[:, 1]] = pr
        out["resid_lgbm"][idx[:, 0], idx[:, 1]] = rl
        out["ridge_plus"][idx[:, 0], idx[:, 1]] = pr + rl
        print(f.year, flush=True)
    ics = {k: ic_series(np.nan_to_num(v), p.y, p.mask, p.dates, test, device="cpu") for k, v in out.items()}
    rows = []
    for k, s in ics.items():
        r = bootstrap_test(s, "mean", n_boot=5000, seed=0)
        rows.append({"signal": k, "ic": r.estimate, "ci_low": r.ci[0], "ci_high": r.ci[1], "p": r.p_value})
    t = paired_bootstrap_test(ics["ridge_plus"], ics["ridge"], "mean", alternative="greater", n_boot=5000, seed=1)
    rows.append({"signal": "ridge_plus minus ridge", "ic": t.estimate, "p": t.p_value})
    df = pd.DataFrame(rows)
    df.to_csv(JIAHENG_DIR / "results" / "diagnostics" / "residual_nonlinearity.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
