"""Rung statistics and paired rung-vs-previous tests of the ladder, saved as CSV and figures."""
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import save_figure, set_style

sys.path.insert(0, str(JIAHENG_DIR / "tools"))
from ladder_report import load_ladder, plot_equity, plot_ladder, rung_stats, step_tests  # noqa: E402

warnings.filterwarnings("ignore")
period = sys.argv[1] if len(sys.argv) > 1 else "dev"
set_style()
ff = build_dataset().panel.ff
lad = load_ladder(period)
out = JIAHENG_DIR / "results" / "ladder" / period
stats = rung_stats(lad, ff["RF"])
stats.to_csv(out / "rung_stats.csv", index=False)
steps = step_tests(lad, ff["RF"])
steps.to_csv(out / "step_tests.csv", index=False)
fig = plot_ladder(stats)
save_figure(fig, JIAHENG_DIR / "figures" / "notebook" / f"fig_ladder_{period}")
mkt = ff["Mkt-RF"] + ff["RF"]
for o in ("max_sharpe", "target_return"):
    fig = plot_equity(lad, [0, 3, 7, 9], o, mkt)
    save_figure(fig, JIAHENG_DIR / "figures" / "notebook" / f"fig_equity_{o}_{period}")
print(stats.round(4).to_string())
print(steps.round(4).to_string())
