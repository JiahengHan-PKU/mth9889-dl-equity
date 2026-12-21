"""Truncation test of the model layer: scramble every label (and feature) after a cut day, rerun the walk-forward,
and check that all scores on days up to the cut are unchanged. Features are already truncation-tested upstream, so
this isolates the training windows, the embargo and any normalisation that could leak through the fit.

    python check_model_lookahead.py --models ridge_w50 mlp
"""
import argparse
import json

import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.alpha.walkforward import ridge_fit_predict, stack
from eqdl.paths import JIAHENG_DIR

DEV = ("2006-01-01", "2015-12-21")
CUTS = ["2008-06-30", "2011-03-31", "2014-09-30"]


def cols_by_year(names):
    sets = json.load(open(JIAHENG_DIR / "results" / "factors" / "sets.json"))["S2"]
    idx = {n: i for i, n in enumerate(names)}
    return {int(y): np.array([idx[n] for n in v]) for y, v in sets.items()}


def ridge_scores(X, y_z, mask, folds, cols):
    out = np.full(mask.shape, np.nan, dtype=np.float32)
    for f in folds:
        Xtr, ytr, _ = stack(X, y_z, mask, f.train, cols[f.year])
        Xte, _, idx = stack(X, y_z, mask, f.test, cols[f.year], need_label=False)
        out[idx[:, 0], idx[:, 1]] = ridge_fit_predict(Xtr, ytr, Xte, 0.1)
    return out


def dl_scores(p, X, y_z, folds, cols, base):
    import torch
    from eqdl.dl.data import build_day_data
    from eqdl.dl.models import NetConfig
    from eqdl.dl.train import TrainConfig, fit_predict
    b = json.load(open(JIAHENG_DIR / "results" / "dl" / f"{base}.json"))
    nc, tc = NetConfig(**b["net"]), TrainConfig(**b["train"])
    d = build_day_data(p)
    d.X = torch.as_tensor(np.asarray(X), device="cuda").half()
    d.y_z = torch.as_tensor(y_z, device="cuda")
    d.has_y = d.y_z != 0
    out = np.full(p.mask.shape, np.nan, dtype=np.float32)
    for f in folds:
        d.set_columns(cols[f.year])
        nc.n_features = len(cols[f.year])
        torch.backends.cudnn.deterministic = True
        s = fit_predict(d, nc, tc, f.train, f.test, seed=0)["scores"]
        idx, v = d.idx[f.test].cpu().numpy(), d.valid[f.test].cpu().numpy()
        r, c = np.nonzero(v)
        out[f.test[r], idx[r, c]] = s[r, c]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ridge_w50"])
    args = ap.parse_args()
    p = build_alpha_panel()
    X0 = np.asarray(p.X)
    cols = cols_by_year(p.names)
    folds = annual_folds(p.dates, DEV[0], DEV[1], train_years=50)
    rows = []
    for m in args.models:
        run = (lambda X, y: ridge_scores(X, y, p.mask, folds, cols)) if m.startswith("ridge") else \
              (lambda X, y: dl_scores(p, X, y, folds, cols, m))
        ref = run(X0, p.y_z)
        for cut in CUTS:
            c = int(p.dates.searchsorted(pd.Timestamp(cut), side="right"))
            rng = np.random.default_rng(0)
            X, y = X0.copy(), p.y_z.copy()
            X[c:] = rng.permutation(X[c:].reshape(-1, X.shape[2])).reshape(X[c:].shape)
            y[c:] = rng.permutation(y[c:].ravel()).reshape(y[c:].shape)
            # labels of rows before the cut whose window crosses the cut are also unknown at the cut
            y[max(0, c - 6):c] = rng.permutation(y[max(0, c - 6):c].ravel()).reshape(y[max(0, c - 6):c].shape)
            new = run(X, y)
            a, b = ref[:c], new[:c]
            both = np.isfinite(a) & np.isfinite(b)
            diff = float(np.nanmax(np.abs(a[both] - b[both]))) if both.any() else 0.0
            later = np.isfinite(ref[c:]) & np.isfinite(new[c:])
            rows.append({"model": m, "cut": cut, "cells_checked": int(both.sum()), "max_abs_diff": diff,
                         "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
                         "changed_after_cut": float(np.mean(ref[c:][later] != new[c:][later]))})
            print(rows[-1], flush=True)
            del X, y
    out = JIAHENG_DIR / "results" / "lookahead_models.csv"
    df = pd.DataFrame(rows)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates(["model", "cut"], keep="last")
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
