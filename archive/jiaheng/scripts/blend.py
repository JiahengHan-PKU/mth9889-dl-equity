"""Addition test: does blending other models into the ridge signal raise the IC significantly?

The blend weight w of the added component (0, 0.25, 0.5, 0.75) is chosen on the tuning years 2003-2005 from
out-of-sample scores of those years (deep models: ``T_<base>`` files from ``run_dl.py --stage T``), frozen, and
applied on the development period. Scores are z-scored per day inside the universe before blending; a component
made of several models is their equal-weight average. Adoption rule: one-sided paired block bootstrap of the blend
over the base, p < 0.10.

    python blend.py --name blend_ridge_mlp --base bench_ridge_S2_w50 --add A_mlp_S2_w50:A_mlp_S2
"""
import argparse
import json

import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series
from eqdl.alpha.walkforward import ridge_fit_predict, stack
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import paired_bootstrap_test

RES = JIAHENG_DIR / "results" / "dl"
WEIGHTS = (0.0, 0.25, 0.5, 0.75)


def cs_z(s, mask):
    s = np.where(mask, s, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True)


def tune_scores_bench(p, model, folds):
    """Tuning-year scores of a benchmark with its frozen hyperparameters (ridge or LightGBM)."""
    from run_benchmarks import cols_by_year, lgb_fit, rf_ridge
    cfg = json.load(open(RES / f"{model}.json"))["hparams"]
    cols = cols_by_year("S2", p.names)
    out = np.full(p.mask.shape, np.nan, dtype=np.float32)
    for f in folds:
        Xtr, ytr, _ = stack(p.X, p.y_z, p.mask, f.train, cols[f.year])
        Xte, _, idx = stack(p.X, p.y_z, p.mask, f.test, cols[f.year], need_label=False)
        if "rfridge" in model:
            out[idx[:, 0], idx[:, 1]] = rf_ridge(Xtr, ytr, Xte, cfg["width"], cfg["lam"])
        elif "ridge" in model:
            out[idx[:, 0], idx[:, 1]] = ridge_fit_predict(Xtr, ytr, Xte, cfg["lam"])
        else:
            out[idx[:, 0], idx[:, 1]] = lgb_fit(Xtr, ytr, Xte, cfg["leaves"], cfg["rounds"])
    return out


def load(p, spec, folds, tune: bool):
    """``spec`` is ``dev_id:tune_id`` (deep model, tuning scores from ``T_<tune_id>``) or a benchmark id."""
    zs, ws = [], []
    for part in spec.split("+"):
        part, _, w = part.partition("*")
        ws.append(float(w) if w else 1.0)
        dev_id, _, tune_id = part.partition(":")
        if tune:
            s = np.load(RES / f"scores_T_{tune_id}.npy") if tune_id else tune_scores_bench(p, dev_id, folds)
        else:
            s = np.load(RES / f"scores_{dev_id}.npy")
        zs.append(cs_z(s, p.mask))
    w = np.asarray(ws) / np.sum(ws)
    return np.nansum(np.stack(zs) * w[:, None, None], 0) / np.isfinite(np.stack(zs)).any(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", required=True, help="component, '+' joins models, 'id*w' weights them, 'dev_id:tune_base' for deep models")
    args = ap.parse_args()
    p = build_alpha_panel()
    p.X = np.asarray(p.X)
    tune = annual_folds(p.dates, "2003-01-01", "2005-12-31", train_years=4)
    tdays = np.concatenate([f.test for f in tune])
    dev = annual_folds(p.dates, "2006-01-01", "2015-12-21", train_years=5)
    ddays = np.concatenate([f.test for f in dev])
    bt, at = load(p, args.base, tune, True), load(p, args.add, tune, True)
    tune_ic = {}
    for w in WEIGHTS:
        s = np.nan_to_num((1 - w) * bt + w * at)
        tune_ic[w] = ic_series(s, p.y, p.mask, p.dates, tdays, device="cpu").mean()
    w = max(tune_ic, key=tune_ic.get)
    bd, ad = load(p, args.base, dev, False), load(p, args.add, dev, False)
    ic_b = ic_series(np.nan_to_num(bd), p.y, p.mask, p.dates, ddays, device="cpu")
    ic_a = ic_series(np.nan_to_num(ad), p.y, p.mask, p.dates, ddays, device="cpu")
    ic_w = {v: ic_series(np.nan_to_num((1 - v) * bd + v * ad), p.y, p.mask, p.dates, ddays, device="cpu")
            for v in WEIGHTS}
    blend = ic_w[w]
    t = paired_bootstrap_test(blend, ic_b, "mean", alternative="greater", n_boot=5000, seed=4)
    rho = np.nanmean([np.corrcoef(x[m], y[m])[0, 1] for x, y, m in
                      zip(bd[ddays], ad[ddays], np.isfinite(bd[ddays]) & np.isfinite(ad[ddays])) if m.sum() > 20])
    row = {"name": args.name, "base": args.base, "add": args.add, "w_tune": w,
           **{f"tune_ic_w{v}": tune_ic[v] for v in WEIGHTS}, "base_ic": ic_b.mean(), "add_ic": ic_a.mean(),
           **{f"dev_ic_w{v}": ic_w[v].mean() for v in WEIGHTS}, "blend_ic": blend.mean(), "gain": t.estimate,
           "p_gain": t.p_value, "adopted": bool(t.p_value < 0.10 and w > 0), "score_corr": rho}
    print(pd.Series(row).to_string())
    blend.to_frame("ic").to_parquet(RES / f"ic_{args.name}.parquet")
    f = JIAHENG_DIR / "results" / "modules" / "blends.csv"
    f.parent.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    if f.exists():
        df = pd.concat([pd.read_csv(f), df]).drop_duplicates("name", keep="last")
    df.to_csv(f, index=False)


if __name__ == "__main__":
    main()
