"""Deep alpha models: Optuna tuning on the pre-development folds, then the development walk-forward.

Each candidate is tuned once on three folds (validate 2003, 2004, 2005, each trained on the 4 preceding years
with the label embargo), frozen, and then run on the annual walk-forward of 2006-2015 with several seeds. The
daily IC series, scores and the frozen configuration of every candidate are saved, and one row per candidate is
appended to ``results/registry.csv``.

Usage:
    python run_dl.py --stage A --set S1 --candidates mlp lstm gru tcn cnn_tf tf gru_ode
    python run_dl.py --stage B --set S1 --base mlp --candidates gat
    python run_dl.py --stage D --set S1 --base mlp --candidates aux_vol loss_wpcc loss_mse
"""
import argparse
import json
import logging
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel, ic_series
from eqdl.alpha.walkforward import Fold
from eqdl.dl.models import NetConfig
from eqdl.dl.runner import make_pool, tune, walk_forward_dl
from eqdl.dl.train import TrainConfig
from eqdl.paths import JIAHENG_DIR

OUT = JIAHENG_DIR / "results" / "dl"
DEV = ("2006-01-01", "2015-12-21")
SEQ_ENCODERS = ("lstm", "gru", "tcn", "cnn_tf", "tf", "gru_ode")


def space(encoder: str):
    def f(trial):
        nu = {"hidden": trial.suggest_categorical("hidden", [16, 32, 64]),
              "dropout": trial.suggest_float("dropout", 0.0, 0.4),
              "layers": trial.suggest_int("layers", 1, 2)}
        tu = {"lr": trial.suggest_float("lr", 2e-4, 3e-3, log=True),
              "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)}
        if encoder in SEQ_ENCODERS:
            nu["seq_len"] = trial.suggest_categorical("seq_len", [20, 40, 60])
        if encoder in ("cnn_tf", "tf"):
            nu["heads"] = trial.suggest_categorical("heads", [2, 4])
        return nu, tu
    return f


def frozen_space(trial):
    return {}, {}


def adv_space(trial):
    return {}, {"adv_eps": trial.suggest_categorical("adv_eps", [0.02, 0.05, 0.1])}


def aug_space(trial):
    return {}, {"noise_std": trial.suggest_categorical("noise_std", [0.05, 0.1, 0.2])}


def cols_by_year(sets_path: Path, set_name: str, names):
    sets = json.load(open(sets_path))[set_name]
    idx = {n: i for i, n in enumerate(names)}
    return {int(y): np.array([idx[n] for n in v]) for y, v in sets.items()}


def append_registry(row: dict):
    f = JIAHENG_DIR / "results" / "registry.csv"
    df = pd.DataFrame([row])
    df.to_csv(f, mode="a", header=not f.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    ap.add_argument("--set", default="S1")
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--base", default=None, help="json of the frozen base candidate for stages B and D")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--train-years", type=int, default=5, help="dev refit window in years (50 = expanding)")
    ap.add_argument("--refit-months", type=int, default=12)
    ap.add_argument("--extra", default="", help="extra feature groups added to every year's set, e.g. interact,cluster")
    ap.add_argument("--target-file", default="", help="training-label override with '{year}', e.g. boost/resid_dev_{year}.npy")
    ap.add_argument("--bootstrap", action="store_true", help="bagging: moving-block bootstrap of the training days per seed")
    ap.add_argument("--period", default="dev", choices=["dev", "holdout"],
                    help="holdout: 2016-2020 walk-forward with S2 from sets_holdout.json (run once, Dec 20)")
    args = ap.parse_args()
    global DEV
    if args.period == "holdout":
        DEV = ("2016-01-01", "2020-11-24")
        args.tag += "_holdout"
    if args.extra:
        os.environ["EQDL_EXTRA"] = args.extra                 # read by build_alpha_panel, also in the workers
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(JIAHENG_DIR / "logs" / f"dl_{args.stage}{args.tag}.log"),
                                  logging.StreamHandler()])
    log = logging.getLogger("dl")
    p = build_alpha_panel()
    sets_file = "sets_holdout.json" if args.period == "holdout" else "sets.json"
    cols = cols_by_year(JIAHENG_DIR / "results" / "factors" / sets_file, args.set, p.names)
    if args.extra:
        ex = np.array([i for i, s in enumerate(p.source) if s == "extra"])
        cols = {y: np.concatenate([c, ex]) for y, c in cols.items()}
    tune_folds = [Fold(f.year, f.train, f.test, val=f.test)
                  for f in annual_folds(p.dates, "2003-01-01", "2005-12-31", train_years=4)]
    dev_folds = annual_folds(p.dates, DEV[0], DEV[1], train_years=args.train_years)
    if args.refit_months != 12:
        from eqdl.alpha.walkforward import periodic_folds
        dev_folds = periodic_folds(p.dates, DEV[0], DEV[1], args.train_years, args.refit_months)
    test = np.concatenate([f.test for f in dev_folds])
    need_adj = args.stage == "B"
    pool = make_pool(args.workers, need_adj=need_adj)
    base_n, base_t = NetConfig(seq_channels=3), TrainConfig(epochs=10)
    if args.base:
        b = json.load(open(OUT / f"{args.base}.json"))
        base_n, base_t = NetConfig(**b["net"]), TrainConfig(**b["train"])
    if args.target_file:
        base_t = replace(base_t, target_file=str(OUT / args.target_file))
    if args.bootstrap:
        base_t = replace(base_t, bootstrap=True)
    for cand in args.candidates:
        t0 = time.time()
        name = f"{args.stage}_{cand}_{args.set}{args.tag}"
        if args.stage == "A":
            nc0 = replace(base_n, encoder=cand, use_features=True)
            nc, tc, study = tune(pool, name, space(cand), nc0, base_t, tune_folds, cols, n_trials=args.trials,
                                 timeout=args.timeout, n_parallel=4)
            best_val = study.best_value
        elif args.stage == "T":
            # stage T: out-of-sample scores of the frozen base on the tuning years (for blend weights)
            nc, tc, best_val = base_n, base_t, float("nan")
            study = type("S", (), {"trials": []})()
            name = f"T_{args.base}{args.tag}"
        elif args.stage == "P":
            # stage P: placebo, the frozen base trained on labels permuted within each day (candidate = seed)
            nc, tc, best_val = base_n, replace(base_t, placebo_seed=int(cand)), float("nan")
            study = type("S", (), {"trials": []})()
            name = f"P_{args.base}{args.tag}_{cand}"
        elif args.stage == "W":
            # stage W: the frozen base, only the refit window changes (no retuning)
            nc, tc, best_val = base_n, base_t, float("nan")
            study = type("S", (), {"trials": []})()
        else:
            # stages B and D: change one switch of the frozen base; only the epoch count is re-chosen
            fn = frozen_space
            if cand in ("gat", "csattn", "gcn"):
                nc, tc = replace(base_n, relation=cand), replace(base_t, epochs=10)
            elif cand == "fattn":
                nc, tc = replace(base_n, feat_attn=True), replace(base_t, epochs=10)
            elif cand in ("adv", "aug"):
                nc, tc = base_n, replace(base_t, epochs=10)
                fn = adv_space if cand == "adv" else aug_space
            elif cand == "fvae":
                nc, tc = replace(base_n, fvae=True), replace(base_t, epochs=12)
            elif cand == "aux_vol":
                nc, tc = replace(base_n, aux_vol=True), replace(base_t, epochs=10, aux_weight=0.2)
            elif cand.startswith("loss_"):
                nc, tc = base_n, replace(base_t, epochs=10, loss=cand[5:])
            else:
                raise ValueError(cand)
            n_tr = 3 if fn is not frozen_space else 1
            nc, tc, study = tune(pool, name, fn, nc, tc, tune_folds, cols, n_trials=n_tr, n_parallel=n_tr)
            best_val = study.best_value
        folds = tune_folds if args.stage == "T" else dev_folds
        days = np.concatenate([f.test for f in folds])
        scores, n_par = walk_forward_dl(pool, p, nc, tc, folds, cols, seeds=tuple(range(args.seeds)))
        ic = ic_series(scores, p.y, p.mask, p.dates, days)
        if args.stage == "P":
            (OUT / "placebo").mkdir(exist_ok=True)
            ic.to_frame("ic").to_parquet(OUT / "placebo" / f"ic_{name}.parquet")
            log.info("%s: placebo dev IC %.4f (%.1f min)", name, ic.mean(), (time.time() - t0) / 60)
            continue
        np.save(OUT / f"scores_{name}.npy", scores)
        ic.to_frame("ic").to_parquet(OUT / f"ic_{name}.parquet")
        json.dump({"net": asdict(nc), "train": asdict(tc), "tune_value": best_val, "n_params": n_par,
                   "trials": len(study.trials)}, open(OUT / f"{name}.json", "w"), indent=1)
        append_registry({"time": pd.Timestamp.now().isoformat(timespec="seconds"), "id": name, "phase": args.stage,
                         "module": {"A": "encoder", "B": "relation", "D": "head/loss", "W": "window"}.get(args.stage, ""),
                         "candidate": cand, "feature_set": args.set, "n_params": n_par, "tune_ic": best_val,
                         "dev_ic": ic.mean(), "epochs": tc.epochs, "minutes": (time.time() - t0) / 60})
        log.info("%s: tune IC %.4f, epochs %d, params %d, dev IC %.4f (%.1f min)", name, best_val, tc.epochs,
                 n_par, ic.mean(), (time.time() - t0) / 60)
    pool.shutdown()


if __name__ == "__main__":
    main()
