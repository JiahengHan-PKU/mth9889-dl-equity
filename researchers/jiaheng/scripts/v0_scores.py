"""Scores of the repaired baseline ML ensemble (rung R9, v0) in the alpha-panel layout, for blends with deep models.

Writes ``results/dl/scores_v0.npy`` (development 2006-2015, taken from the saved R9 run) and
``results/dl/scores_T_v0.npy`` (out-of-sample on the tuning years 2003-2005, same walk-forward: 520-day window,
refit every 5 days, label embargo), both [T, N] aligned with ``build_alpha_panel()``.

    python v0_scores.py
"""
import pickle

import numpy as np
import pandas as pd

from eqdl.alpha import build_alpha_panel
from eqdl.ladder import Context, build_signal, ladder
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"


def to_panel(scores: pd.DataFrame, p) -> np.ndarray:
    s = scores.reindex(index=p.dates, columns=p.tickers).to_numpy(np.float32)
    return np.where(p.mask, s, np.nan)


def main():
    p = build_alpha_panel()
    dev = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["scores"]
    np.save(RES / "dl" / "scores_v0.npy", to_panel(dev, p))
    sig = build_signal(Context(), ladder()[9], "2003-01-01", "2005-12-31")
    sc = sig["scores"].iloc[sig["rows"]]
    np.save(RES / "dl" / "scores_T_v0.npy", to_panel(sc, p))
    print("dev rows", int(np.isfinite(to_panel(dev, p)).any(1).sum()), "tune rows", len(sc), flush=True)


if __name__ == "__main__":
    main()
