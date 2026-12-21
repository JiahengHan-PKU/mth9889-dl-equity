"""Validation IC by epoch (10 epochs) of each frozen stage-A configuration on the tuning folds, with the same seeds
as the search. Output: results/dl/trace/frozen_<encoder>.json with the curve and the tuning IC at the frozen epoch.

Usage:
    python frozen_curve.py --candidates mlp gru lstm tcn cnn_tf tf gru_ode
"""
import argparse
import json
from dataclasses import replace

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.alpha.walkforward import Fold
from eqdl.dl.models import NetConfig
from eqdl.dl.runner import evaluate_trial, make_pool
from eqdl.dl.train import TrainConfig
from eqdl.paths import JIAHENG_DIR
from run_dl import cols_by_year

D = JIAHENG_DIR / "results" / "dl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    p = build_alpha_panel()
    cols = cols_by_year(JIAHENG_DIR / "results" / "factors" / "sets.json", "S2", p.names)
    folds = [Fold(f.year, f.train, f.test, val=f.test)
             for f in annual_folds(p.dates, "2003-01-01", "2005-12-31", train_years=4)]
    pool = make_pool(args.workers, need_adj=False)
    for cand in args.candidates:
        b = json.load(open(D / f"A_{cand}_S2.json"))
        nc, tc = NetConfig(**b["net"]), replace(TrainConfig(**b["train"]), epochs=10)
        val, ep, curve = evaluate_trial(pool, nc, tc, folds, cols)
        json.dump({"curve": [float(c) for c in curve], "frozen_epoch": b["train"]["epochs"],
                   "frozen_value": b["tune_value"], "best_epoch_rerun": ep},
                  open(D / "trace" / f"frozen_{cand}.json", "w"), indent=1)
        print(cand, "frozen", b["tune_value"], "rerun at frozen epoch", curve[b["train"]["epochs"] - 1], flush=True)
    pool.shutdown()


if __name__ == "__main__":
    main()
