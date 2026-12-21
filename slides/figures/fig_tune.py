"""Optuna search of one encoder on the tuning folds (validate 2003, 2004, 2005): (a) tuning IC of each trial in
order with the running best, (b) tuning IC against the learning rate, coloured by width, (c) validation IC by
epoch of the best trial, which fixes the number of epochs. Reads results/dl/trace/trials_<encoder>.csv.

Usage: python fig_tune.py mlp gru ...   (no argument: every encoder with a trace file)
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

T = JIAHENG_DIR / "results" / "dl" / "trace"
WCOL = {16: LIGHT, 32: ORANGE, 64: NAVY}


def plot(enc):
    t = pd.read_csv(T / f"trials_{enc}.csv").sort_values("number")
    best = t.loc[t.value.idxmax()]
    fig, ax = plt.subplots(1, 3, figsize=(122 * MM, 36 * MM), layout="constrained")
    a = ax[0]
    a.scatter(t.number + 1, t.value * 100, s=7, color=GRAY, zorder=2)
    a.step(t.number + 1, t.value.cummax() * 100, where="post", color=ORANGE, lw=1.1, label="best so far")
    a.set_xlabel("Trial")
    a.set_ylabel(r"Tuning IC ($\times 10^{-2}$)")
    a.legend(frameon=False, fontsize=6, loc="lower right")
    a.set_title("(a) Search", fontsize=7, loc="left")
    a = ax[1]
    for h, g in t.groupby("hidden"):
        a.scatter(g.lr, g.value * 100, s=8, color=WCOL.get(h, GRAY), label=f"width {h}",
                  edgecolor="black" if h == 16 else "none", linewidth=0.3)
    a.scatter([best.lr], [best.value * 100], s=40, facecolor="none", edgecolor="black", lw=0.8)
    a.set_xscale("log")
    a.set_xlabel("Learning rate")
    a.legend(frameon=False, fontsize=5.6, loc="lower right", handletextpad=0.1, borderaxespad=0.2)
    a.set_title("(b) Trials by learning rate", fontsize=7, loc="left")
    a = ax[2]
    c = np.array(json.loads(best.curve)) * 100
    a.plot(np.arange(1, len(c) + 1), c, color=NAVY, marker="o", ms=2.5, lw=1)
    e = int(best.best_epoch)
    a.axvline(e, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
    a.text(e + 0.3, c.min(), f"epoch {e}", color=ORANGE, fontsize=6, va="bottom")
    a.set_xlabel("Epoch")
    a.set_title("(c) Best trial by epoch", fontsize=7, loc="left")
    save(fig, f"fig_tune_{enc}")
    print(enc, len(t), "best", round(best.value, 4), {k: best[k] for k in t.columns if k not in ("curve",)})


encs = sys.argv[1:] or sorted(p.stem[7:] for p in T.glob("trials_*.csv"))
for e in encs:
    plot(e)
