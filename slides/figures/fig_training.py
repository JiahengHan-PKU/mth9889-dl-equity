"""How the encoders were trained and tuned on the tuning folds (validate 2003, 2004, 2005 on the 4 preceding years):
(a) tuning IC of each Optuna trial of the MLP with the running best, (b) the same trials against the learning rate,
coloured by width, (c) validation IC by epoch of each frozen configuration, marker at the frozen epoch.
Reads results/dl/trace/trials_<encoder>.csv (scripts/tune_trace.py) and frozen_<encoder>.json (scripts/frozen_curve.py).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

T = JIAHENG_DIR / "results" / "dl" / "trace"
WCOL = {16: LIGHT, 32: ORANGE, 64: NAVY}
ENC = [("mlp", "MLP", ORANGE, "o"), ("lstm", "LSTM", NAVY, "s"), ("gru", "GRU", "#4C9BE8", "^"),
       ("tcn", "TCN", GRAY, "v"), ("gru_ode", "Neural ODE", "#8C6BB1", "D"), ("tf", "Transformer", "#2CA02C", "P"),
       ("cnn_tf", "CNN-Transf.", "black", "X")]

t = pd.read_csv(T / "trials_mlp.csv").sort_values("number")
best = t.loc[t.value.idxmax()]
fig, ax = plt.subplots(1, 3, figsize=(124 * MM, 40 * MM), layout="constrained",
                       gridspec_kw=dict(width_ratios=[1, 1, 1.45]))
a = ax[0]
a.scatter(t.number + 1, t.value * 100, s=7, color=GRAY, zorder=2, label="trial")
a.step(t.number + 1, t.value.cummax() * 100, where="post", color=ORANGE, lw=1.1, label="best so far")
a.set_xlabel("Trial")
a.set_ylabel(r"Tuning IC ($\times 10^{-2}$)")
a.legend(frameon=False, fontsize=5.8, loc="lower right", borderaxespad=0.2)
a.set_title("(a) MLP search", fontsize=7, loc="left")
a = ax[1]
for h, g in t.groupby("hidden"):
    a.scatter(g.lr, g.value * 100, s=8, color=WCOL.get(h, GRAY), label=f"width {h}",
              edgecolor="black" if h == 16 else "none", linewidth=0.3)
a.scatter([best.lr], [best.value * 100], s=40, facecolor="none", edgecolor="black", lw=0.8)
a.set_xscale("log")
a.minorticks_off()
a.set_xticks([3e-4, 1e-3, 3e-3], ["3e-4", "1e-3", "3e-3"])
a.set_xlabel("Learning rate")
a.legend(frameon=False, fontsize=5.6, loc="upper left", handletextpad=0.1, borderaxespad=0.2)
a.set_title("(b) MLP by learning rate", fontsize=7, loc="left")
a = ax[2]
for key, lab, col, mk in ENC:
    d = json.load(open(T / f"frozen_{key}.json"))
    c = np.array(d["curve"]) * 100
    e = d["frozen_epoch"]
    a.plot(np.arange(1, len(c) + 1), c, color=col, lw=0.9, label=lab)
    a.plot([e], [c[e - 1]], marker=mk, ms=3.6, color=col, mec="white", mew=0.4, ls="none")
a.set_xticks(range(1, 11))
a.set_xlabel("Epoch")
a.set_ylabel(r"Validation IC ($\times 10^{-2}$)")
a.legend(frameon=False, fontsize=5.4, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.2,
         borderaxespad=0.2)
a.set_title("(c) Frozen encoders by epoch", fontsize=7, loc="left")
save(fig, "fig_training")
print("mlp trials", len(t), "best", round(best.value, 4))
