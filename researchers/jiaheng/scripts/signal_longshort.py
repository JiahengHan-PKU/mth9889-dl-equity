"""Signal-level PnL without the optimiser: does a higher IC become a higher Sharpe?

For each signal: every day, equal-weight long the top quintile and short the bottom quintile of the universe
(dollar neutral, gross 2), traded at the close of t+1, held 5 days as one of 5 staggered tranches, 10 bps per unit
of turnover. Also the long-only top-quintile book minus the equal-weight universe (active return). Paired
block-bootstrap Sharpe tests against the v0 signal (R9 scores).

    python signal_longshort.py
"""
import pickle

import numpy as np
import pandas as pd

from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import bootstrap_test, paired_bootstrap_test

RES = JIAHENG_DIR / "results"
NAMES = ["dl_bag_w8", "dl_ens_w8", "v2_ridge_rfridge_w8", "rfridge_w8", "ridge_w8", "lgbm_w8", "mlp_w8", "cnn_tf_w8"]
COST = 10 / 1e4


def book_returns(sig, ret, uni, long_short=True):
    s = sig.where(uni)
    r = s.rank(axis=1, pct=True)
    n_long = (r > 0.8).sum(1).replace(0, np.nan)
    w_l = (r > 0.8).div(n_long, axis=0)
    if long_short:
        n_short = (r <= 0.2).sum(1).replace(0, np.nan)
        w = w_l - (r <= 0.2).div(n_short, axis=0)
    else:
        w = w_l - uni.div(uni.sum(1), axis=0)          # active weights against the equal-weight universe
    w = w.fillna(0.0)
    # signal of day t is traded at the close of t+1 and earns the returns of days t+2..t+6 (one fifth per tranche),
    # so the book held over day d averages the signals of days d-6..d-2
    book = sum(w.shift(2 + k) for k in range(5)) / 5
    gross = (book * ret).sum(1)
    turn = book.diff().abs().sum(1)
    return (gross - COST * turn).iloc[7:], turn.iloc[7:].mean() * 252


def main():
    ds = build_dataset()
    sigs = {n: pd.read_parquet(RES / "signals" / f"{n}.parquet") for n in NAMES}
    idx = sigs[NAMES[0]].index
    cols = sigs[NAMES[0]].columns
    r9 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["scores"]
    sigs = {"v0_R9": r9.reindex(index=idx, columns=cols), **sigs}
    ret = ds.panel.total_return.reindex(index=idx, columns=cols).fillna(0.0)    # return of day d (close d-1 to d)
    uni = ds.universe.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    rows, series = [], {}
    for name, s in sigs.items():
        for kind, ls in (("long-short", True), ("active long-only", False)):
            r, turn = book_returns(s, ret, uni, ls)
            series[(name, kind)] = r
            t = bootstrap_test(r, "sharpe", periods_per_year=252, n_boot=3000, seed=0)
            rows.append({"signal": name, "book": kind, "ann_return": r.mean() * 252, "ann_vol": r.std() * np.sqrt(252),
                         "sharpe": t.estimate, "sharpe_lo": t.ci[0], "sharpe_hi": t.ci[1], "turnover_per_year": turn})
    df = pd.DataFrame(rows)
    for i, row in df.iterrows():
        if row.signal != "v0_R9":
            a, b = series[(row.signal, row.book)], series[("v0_R9", row.book)]
            t = paired_bootstrap_test(a, b, "sharpe", alternative="greater", periods_per_year=252, n_boot=3000, seed=1)
            df.loc[i, "sharpe_gain_vs_v0"], df.loc[i, "p_vs_v0"] = t.estimate, t.p_value
    df.to_csv(RES / "pnl" / "signal_longshort.csv", index=False)
    pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in series.items()}).to_parquet(RES / "pnl" / "signal_longshort_returns.parquet")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
