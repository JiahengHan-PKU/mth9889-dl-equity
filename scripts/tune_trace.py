"""Re-run the stage-A Optuna search of each encoder on S2 and save every trial (the original runs kept only the
best one). Same search space, folds (validate 2003, 2004, 2005 on 4 preceding years), sampler seed and trial budget
as run_dl.py stage A. Output: results/dl/trace/trials_<encoder>.csv with parameters, tuning IC and best epoch, and
the averaged validation curve of each trial.

Usage:
    python tune_trace.py --candidates mlp lstm gru tcn cnn_tf tf gru_ode
"""
import argparse
import json
import logging
from dataclasses import replace

import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.alpha.walkforward import Fold
from eqdl.dl.models import NetConfig
from eqdl.dl.runner import make_pool, tune
from eqdl.dl.train import TrainConfig
from eqdl.paths import JIAHENG_DIR
from run_dl import cols_by_year, space

OUT = JIAHENG_DIR / "results" / "dl" / "trace"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(JIAHENG_DIR / "logs" / "tune_trace.log"), logging.StreamHandler()])
    log = logging.getLogger("trace")
    p = build_alpha_panel()
    cols = cols_by_year(JIAHENG_DIR / "results" / "factors" / "sets.json", "S2", p.names)
    folds = [Fold(f.year, f.train, f.test, val=f.test)
             for f in annual_folds(p.dates, "2003-01-01", "2005-12-31", train_years=4)]
    pool = make_pool(args.workers, need_adj=False)
    base_n, base_t = NetConfig(seq_channels=3), TrainConfig(epochs=10)
    for cand in args.candidates:
        nc0 = replace(base_n, encoder=cand, use_features=True)
        _, _, study = tune(pool, cand, space(cand), nc0, base_t, folds, cols, n_trials=args.trials, timeout=900,
                           n_parallel=4)
        rows = [dict(number=t.number, value=t.value, best_epoch=t.user_attrs.get("best_epoch"),
                     curve=json.dumps(t.user_attrs.get("curve")), **t.params)
                for t in study.trials if t.value is not None]
        pd.DataFrame(rows).to_csv(OUT / f"trials_{cand}.csv", index=False)
        log.info("%s: %d trials, best %.4f", cand, len(rows), study.best_value)
    pool.shutdown()


if __name__ == "__main__":
    main()
