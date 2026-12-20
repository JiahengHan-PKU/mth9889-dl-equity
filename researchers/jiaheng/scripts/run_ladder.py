"""Run the bug-fix ladder (rungs R0 to R9) on one period and save per-rung results.

Each rung is run in turn, each using every CPU core for the walk-forward retrains and the optimiser. Walk-forward
signals are cached by the switches that affect them, so rungs that only change the portfolio step reuse them.

Outputs in ``researchers/jiaheng/results/ladder/<period>/``:
    R<k>.pkl          rung switches, IC series, scores, per-objective daily returns, trade logs, optimiser statuses
    summary.csv       one row per rung and objective: IC, performance, turnover, cost, statuses

Usage:
    python run_ladder.py --period dev [--rungs 0 1 2]
"""
import argparse
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eqdl.evaluation.metrics import performance
from eqdl.ladder import HOLD, Context, ladder, run_rung
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import bootstrap_test

# The last decision of a period is placed so that its holding window ends inside the period (no holdout returns).
PERIODS = {"repro": ("2018-11-01", "2020-11-24"),
           "dev": ("2006-01-01", "2015-12-21"),
           "holdout": ("2016-01-01", "2020-11-13")}
OUT = JIAHENG_DIR / "results" / "ladder"
LOGS = JIAHENG_DIR / "logs"


def summarise(out: dict, ctx: Context) -> pd.DataFrame:
    """One row per objective with the IC and performance of a rung."""
    ic = out["ic"].dropna()
    ic_test = bootstrap_test(ic.to_numpy(), "mean", alternative="two-sided", n_boot=10000, seed=0)
    k = 1 if out["rung"]["book"] == "weekly" else HOLD
    rows = []
    for o, b in out["books"].items():
        r = b.returns
        years = len(r) / 252
        n_trades = len(b.trades)
        book_turnover = b.trades["turnover"].sum() / k / years if n_trades else 0.0   # book-level, per year
        row = {"rung": out["rung"]["name"], "objective": o, "ic_mean": ic.mean(), "ic_se": ic_test.se,
               "ic_p": ic_test.p_value, "ic_n": len(ic)}
        row.update(performance(r, ctx.ff["RF"].reindex(r.index), periods=252))
        row["turnover_per_year"] = book_turnover
        row["cost_per_year"] = book_turnover * 10 / 1e4
        row.update({f"n_{s}": int(c) for s, c in out["status"][o].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=list(PERIODS), default="dev")
    ap.add_argument("--rungs", type=int, nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=None)
    args = ap.parse_args()
    start, end = PERIODS[args.period]
    out_dir = OUT / args.period
    out_dir.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(LOGS / f"ladder_{args.period}.log"), logging.StreamHandler()])
    log = logging.getLogger("ladder")
    ctx = Context()
    rungs = ladder()
    todo = args.rungs if args.rungs is not None else list(range(len(rungs)))
    log.info("period %s %s..%s, rungs %s", args.period, start, end, todo)
    for i in todo:
        rung = rungs[i]
        t0 = time.time()
        out = run_rung(ctx, rung, start, end, cache_dir=OUT / "cache", n_jobs=args.n_jobs)
        slim = {"rung": out["rung"], "ic": out["ic"], "scores": out["scores"], "status": out["status"],
                "returns": {o: b.returns for o, b in out["books"].items()},
                "trades": {o: b.trades for o, b in out["books"].items()}}
        pickle.dump(slim, open(out_dir / f"R{i}.pkl", "wb"))
        s = summarise(out, ctx)
        s.to_csv(out_dir / f"R{i}_summary.csv", index=False)
        log.info("%s done in %.0fs | IC %.4f (p %.3f) | Sharpe %s", rung.name, time.time() - t0, s["ic_mean"].iloc[0],
                 s["ic_p"].iloc[0], " ".join(f"{o}={v:.2f}" for o, v in zip(s["objective"], s["Sharpe"])))
    parts = sorted(out_dir.glob("R*_summary.csv"), key=lambda p: int(p.stem[1:].split("_")[0]))
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(out_dir / "summary.csv", index=False)
    log.info("summary written to %s", out_dir / "summary.csv")


if __name__ == "__main__":
    main()
