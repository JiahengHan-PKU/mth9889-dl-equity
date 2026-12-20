"""Data split: what each part of the pipeline uses in each period (train, validation, test, holdout)."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save

VAL = "#7FA7D1"
COL = {"train": LIGHT, "val": VAL, "test": NAVY, "hold": ORANGE}
TXT = {"train": "black", "val": "black", "test": "white", "hold": "white"}
END = 2020.9
ROWS = [  # (label, [(start, end, role, text)])
    ("Feature selection", [(2006, 2016, "test", "selection rule chosen"),
                           (2016, END, "hold", "frozen")]),
    ("Deep alpha model", [(2003, 2006, "val", ""), (2006, 2016, "test", "model chosen"),
                          (2016, END, "hold", "frozen")]),
    ("Covariance matrix", [(2006, 2016, "test", "estimator chosen"), (2016, END, "hold", "frozen")]),
    ("Optimiser and costs", [(2003, 2006, "val", ""), (2006, 2016, "test", "book design chosen"),
                             (2016, END, "hold", "frozen")]),
    ("Baseline v0", [(2006, 2016, "test", "repairs tested"), (2016, END, "hold", "frozen")]),
    ("Yearly refit, e.g. 2010", [(2002, 2010, "train", "8-year window"), (2010, 2011, "test", "")]),
]

fig, ax = plt.subplots(figsize=(84 * MM, 50 * MM), layout="constrained")
h = 0.62
for k, (label, segs) in enumerate(ROWS):
    y = -k
    for a, b, role, text in segs:
        ax.barh(y, b - a, left=a, height=h, color=COL[role], lw=0)
        if text:
            ax.text((a + b) / 2, y, text, ha="center", va="center", color=TXT[role], fontsize=5.6)
for x in (2003, 2006, 2016):
    ax.axvline(x, color=GRAY, lw=0.4, ls=(0, (2, 2)), zorder=0)
top = 0.75
for a, b, text in [(1998, 2003, "History"), (2003, 2006, "Tune"), (2006, 2016, "Development"),
                   (2016, END, "Holdout")]:
    ax.text((a + b) / 2, top, text, ha="center", va="bottom", color=NAVY, fontsize=6.4, fontweight="bold")
ax.set_yticks([-k for k in range(len(ROWS))], [r[0] for r in ROWS])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(1998, END)
ax.set_ylim(-len(ROWS) + 0.5, top + 0.55)
ax.set_xticks([1998, 2003, 2006, 2010, 2016, 2020])
ax.legend(handles=[Patch(color=COL[r], label=t) for r, t in
                   [("train", "Training data"), ("val", "Tuning"), ("test", "Model selection (walk-forward)"),
                    ("hold", "Holdout")]],
          loc="upper center", bbox_to_anchor=(0.42, -0.13), ncol=4, fontsize=6, handlelength=1.2,
          columnspacing=1.0, handletextpad=0.4)
ax.text(2011.3, -5, "forecast 2010", ha="left", va="center", fontsize=5.6, color=NAVY)
save(fig, "fig_split")
