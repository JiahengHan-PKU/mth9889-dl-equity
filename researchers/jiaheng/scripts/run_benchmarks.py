"""Non-deep benchmarks for Module A: ridge, random-feature ridge and LightGBM on a feature set.

Hyperparameters (ridge penalty, random-feature width and penalty, LightGBM leaves and rounds) are chosen on the
same tuning folds as the deep models (validation years 2003-2005, 4-year training windows), then frozen for the
annual walk-forward on the development period. Scores and daily IC go to ``results/dl/`` with the ``bench_``
prefix and one row per model is appended to ``results/registry.csv``.

    python run_benchmarks.py --set S2
"""
import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import torch

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series
from eqdl.alpha.walkforward import ridge_fit_predict, stack
from eqdl.paths import JIAHENG_DIR

DEV = ("2006-01-01", "2015-12-21")
OUT = JIAHENG_DIR / "results" / "dl"


def cols_by_year(set_name, names):
    sets = json.load(open(JIAHENG_DIR / "results" / "factors" / "sets.json"))[set_name]
    idx = {n: i for i, n in enumerate(names)}
    return {int(y): np.array([idx[n] for n in v]) for y, v in sets.items()}


def rf_ridge(Xtr, ytr, Xte, width, lam, seed=0):
    """Random-feature ridge (Kelly, Malamud and Zhou): ridge on ``width`` random Fourier features of the inputs.
    The Gram matrix is accumulated in float32 on the GPU and solved in float64."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    W = torch.randn(Xtr.shape[1], width // 2, device="cuda", generator=g) / np.sqrt(Xtr.shape[1])
    def phi(X):
        Z = torch.as_tensor(X, device="cuda", dtype=torch.float32) @ W
        return torch.cat([torch.cos(Z), torch.sin(Z)], 1)
    A = phi(Xtr)
    mu = A.mean(0)
    A -= mu
    b = torch.as_tensor(ytr, device="cuda", dtype=torch.float32)
    G = (A.T @ A).double() + lam * len(A) * torch.eye(width, device="cuda", dtype=torch.float64)
    w = torch.linalg.solve(G, (A.T @ (b - b.mean())).double()).float()
    del A
    return ((phi(Xte) - mu) @ w).cpu().numpy()


def lgb_fit(Xtr, ytr, Xte, leaves, rounds, seed=0):
    import lightgbm as lgb
    prm = dict(objective="regression", learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=500,
               feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1,
               num_threads=12, seed=seed)
    return lgb.train(prm, lgb.Dataset(Xtr, ytr), rounds).predict(Xte).astype(np.float32)


def run(p, folds, cols, fn):
    T, N = p.mask.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for f in folds:
        Xtr, ytr, _ = stack(p.X, p.y_z, p.mask, f.train, cols[f.year])
        Xte, _, idx = stack(p.X, p.y_z, p.mask, f.test, cols[f.year], need_label=False)
        out[idx[:, 0], idx[:, 1]] = fn(Xtr, ytr, Xte)
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="S2")
    ap.add_argument("--train-years", type=int, default=5)
    ap.add_argument("--refit-months", type=int, default=12)
    ap.add_argument("--models", nargs="+", default=["ridge", "rfridge", "lgbm"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(JIAHENG_DIR / "logs" / "benchmarks.log"),
                                  logging.StreamHandler()])
    log = logging.getLogger("bench")
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    cols = cols_by_year(args.set, p.names)
    tune = annual_folds(p.dates, "2003-01-01", "2005-12-31", train_years=4)
    dev = annual_folds(p.dates, DEV[0], DEV[1], train_years=args.train_years)
    if args.refit_months != 12:
        from eqdl.alpha.walkforward import periodic_folds
        dev = periodic_folds(p.dates, DEV[0], DEV[1], args.train_years, args.refit_months)
    tune_days = np.concatenate([f.test for f in tune])
    test = np.concatenate([f.test for f in dev])
    grids = {
        "ridge": [dict(lam=l) for l in (0.01, 0.1, 1.0, 10.0)],
        "rfridge": [dict(width=w, lam=l) for w in (1024, 8192) for l in (0.1, 1.0, 10.0)],
        "lgbm": [dict(leaves=l, rounds=r) for l in (7, 31) for r in (150, 400)],
    }
    fns = {"ridge": lambda h: (lambda a, b, c: ridge_fit_predict(a, b, c, h["lam"])),
           "rfridge": lambda h: (lambda a, b, c: rf_ridge(a, b, c, h["width"], h["lam"])),
           "lgbm": lambda h: (lambda a, b, c: lgb_fit(a, b, c, h["leaves"], h["rounds"]))}
    for model in args.models:
        grid = grids[model]
        t0 = time.time()
        vals = [ic_series(run(p, tune, cols, fns[model](h)), p.y, p.mask, p.dates, tune_days).mean() for h in grid]
        h = grid[int(np.nanargmax(vals))]
        sc = run(p, dev, cols, fns[model](h))
        ic = ic_series(sc, p.y, p.mask, p.dates, test)
        name = f"bench_{model}_{args.set}" + ("" if args.train_years == 5 else f"_w{args.train_years}") \
            + ("" if args.refit_months == 12 else f"_r{args.refit_months}m")
        np.save(OUT / f"scores_{name}.npy", sc)
        ic.to_frame("ic").to_parquet(OUT / f"ic_{name}.parquet")
        json.dump({"hparams": h, "grid": grid, "tune_ic": vals}, open(OUT / f"{name}.json", "w"), indent=1)
        row = {"time": pd.Timestamp.now().isoformat(timespec="seconds"), "id": name, "phase": "A",
               "module": "encoder", "candidate": model, "feature_set": args.set, "n_params": np.nan,
               "tune_ic": max(vals), "dev_ic": ic.mean(), "epochs": np.nan, "minutes": (time.time() - t0) / 60}
        f = JIAHENG_DIR / "results" / "registry.csv"
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
        log.info("%s: %s tune IC %.4f dev IC %.4f (%.1f min)", name, h, max(vals), ic.mean(), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
