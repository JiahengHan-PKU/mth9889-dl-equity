"""Preliminary PnL of the candidate alphas under the unchanged R9 portfolio settings (dev period only).

Each signal in ``results/signals/`` replaces the R9 walk-forward scores; expected returns, Ledoit-Wolf covariance,
the three optimiser objectives, the daily 5-tranche book, one-day lag and 10 bps costs are exactly those of rung R9.
Nothing is tuned here: this is the starting point for the portfolio and monetisation stage.

    python run_signal_pnl.py --signals v2_ridge_rfridge_w8 ridge_w8 mlp_w8
"""
import argparse
import logging
import pickle
import time

import pandas as pd

from eqdl.ladder import Context, ladder, run_rung
from eqdl.paths import JIAHENG_DIR
from run_ladder import OUT as LADDER, PERIODS, summarise

RES = JIAHENG_DIR / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals", nargs="+", required=True)
    ap.add_argument("--n-jobs", type=int, default=None)
    args = ap.parse_args()
    out_dir = RES / "pnl"
    out_dir.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(JIAHENG_DIR / "logs" / "signal_pnl.log"),
                                  logging.StreamHandler()])
    log = logging.getLogger("pnl")
    ctx = Context()
    rung = ladder()[9]
    start, end = PERIODS["dev"]
    for name in args.signals:
        t0 = time.time()
        sc = pd.read_parquet(RES / "signals" / f"{name}.parquet")
        out = run_rung(ctx, rung, start, end, cache_dir=LADDER / "cache", n_jobs=args.n_jobs, scores_override=sc)
        out["rung"]["name"] = f"R9 + {name}"
        pickle.dump({"rung": out["rung"], "ic": out["ic"], "status": out["status"],
                     "returns": {o: b.returns for o, b in out["books"].items()},
                     "trades": {o: b.trades for o, b in out["books"].items()}}, open(out_dir / f"{name}.pkl", "wb"))
        s = summarise(out, ctx)
        s.to_csv(out_dir / f"{name}_summary.csv", index=False)
        log.info("%s done in %.0fs | IC %.4f | Sharpe %s", name, time.time() - t0, s["ic_mean"].iloc[0],
                 " ".join(f"{o}={v:.2f}" for o, v in zip(s["objective"], s["Sharpe"])))


if __name__ == "__main__":
    main()
