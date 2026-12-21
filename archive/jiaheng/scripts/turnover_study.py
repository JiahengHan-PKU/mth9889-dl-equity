"""Exploratory turnover study at the signal level (input for the monetisation stage, not an adoption decision).

Same quintile books as signal_longshort.py (long-short dollar neutral, and top quintile minus the equal-weight
universe), traded at the close of t+1. Two ways to trade slower:
  - smooth the signal with an exponential moving average of half-life h days before ranking,
  - hold each tranche L days (L staggered tranches, so 1/L of the book is re-formed every day).
For every (signal, h, L) the gross return and the turnover are kept, so net Sharpe can be read at any cost level.
All numbers are on the development period, so picking the best cell is in-sample and needs a test later.

    python turnover_study.py
"""
import itertools
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
NAMES = ["dl_bag_w8", "dl_ens_w8", "v2_ridge_rfridge_w8", "rfridge_w8", "ridge_w8", "mlp_w8", "cnn_tf_w8", "lgbm_w8",
         "h1_rfridge", "h3_rfridge", "h5_rfridge", "h10_rfridge", "h20_rfridge"]
HALF_LIVES = [0, 1, 2, 3, 5, 10]
HOLDS = [1, 3, 5, 10, 20]
COSTS_BPS = [0, 5, 10, 20]


def weights(sig, uni, long_short):
    r = sig.where(uni).rank(axis=1, pct=True)
    w = (r > 0.8).div((r > 0.8).sum(1).replace(0, np.nan), axis=0)
    if long_short:
        w = w - (r <= 0.2).div((r <= 0.2).sum(1).replace(0, np.nan), axis=0)
    else:
        w = w - uni.div(uni.sum(1), axis=0)
    return w.fillna(0.0)


def run_signal(name, sig, ret, uni):
    rows, series = [], {}
    for h in HALF_LIVES:
        s = sig if h == 0 else sig.ewm(halflife=h, min_periods=1).mean()
        for ls in (True, False):
            w = weights(s, uni, ls)
            for L in HOLDS:
                book = sum(w.shift(2 + k) for k in range(L)) / L
                gross = (book * ret).sum(1).iloc[25:]
                turn = book.diff().abs().sum(1).iloc[25:]
                kind = "long-short" if ls else "active long-only"
                row = {"signal": name, "book": kind, "half_life": h, "hold": L,
                       "turnover_per_year": turn.mean() * 252}
                for c in COSTS_BPS:
                    net = gross - c / 1e4 * turn
                    row[f"sharpe_{c}bps"] = net.mean() / net.std() * np.sqrt(252)
                    row[f"ann_ret_{c}bps"] = net.mean() * 252
                rows.append(row)
                series[f"{name}|{kind}|h{h}|L{L}|gross"] = gross
                series[f"{name}|{kind}|h{h}|L{L}|turn"] = turn
    return rows, series


def main():
    ds = build_dataset()
    sigs = {n: pd.read_parquet(RES / "signals" / f"{n}.parquet") for n in NAMES}
    idx, cols = sigs[NAMES[0]].index, sigs[NAMES[0]].columns
    r9 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["scores"]
    sigs = {"v0_R9": r9.reindex(index=idx, columns=cols), **sigs}
    ret = ds.panel.total_return.reindex(index=idx, columns=cols).fillna(0.0)
    uni = ds.universe.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    out = Parallel(n_jobs=12)(delayed(run_signal)(n, s, ret, uni) for n, s in sigs.items())
    df = pd.DataFrame([r for rows, _ in out for r in rows])
    (RES / "monetisation").mkdir(exist_ok=True)
    df.to_csv(RES / "monetisation" / "turnover_grid.csv", index=False)
    pd.DataFrame({k: v for _, s in out for k, v in s.items()}).to_parquet(RES / "monetisation" / "turnover_grid_series.parquet")
    show = df[(df.signal == "v2_ridge_rfridge_w8")].pivot_table(index=["book", "half_life"], columns="hold",
                                                                    values="sharpe_10bps")
    print(show.round(2).to_string())


if __name__ == "__main__":
    main()
