"""Assignment metrics for the final books, same optimiser, period (2006-2015) and costs for every signal.

Market-neutral long-short (FF5, dollar and sector neutral, 10% vol cap) and long-only control (5% cap, 5% tracking
error to the equal-weight universe), bagged MLP vs the instructor baseline signal (v0 = ladder R9), AUM $10M, Y = 1.
Long-short returns are already excess returns (self-financing), long-only Sharpe uses the FF risk-free rate.
Significance: paired stationary block bootstrap of the Sharpe difference, one-sided (deep > v0), 10,000 draws.
Output: results/monetisation/final_metrics.csv
"""
import sys

import pandas as pd

from eqdl.data import build_dataset
from eqdl.evaluation.metrics import performance
from eqdl.stats import bootstrap_test, paired_bootstrap_test
from opt_ls import OUT

ds = build_dataset()
rf = ds.panel.ff["RF"]
D = OUT / "daily"
H = "_holdout" if "--holdout" in sys.argv else ""
f = lambda s, lo: pd.read_parquet(D / f"opt_compare_ff5{H}_hl0_kappa2.0_neutralff5_signal{s}_long_only{lo}.parquet")
SIGS = (("bag", "Bagged MLP"), ("v0", "Baseline v0")) + ((("s1", "Bagged MLP, all features"),) if H else ())
rows = []
for lo, book in ((False, "Long-short"), (True, "Long-only")):
    x = {s: f(s, lo) for s, _ in SIGS}
    for s, name in SIGS:
        d = x[s]
        r = performance(d.net, rf * 0 if not lo else rf, turnover=d.turnover.mean() * 252,
                        cost_per_year=252 * (d.spread + d.fees + d.impact).mean())
        r["Gross Sharpe"] = performance(d.gross, rf * 0 if not lo else rf)["Sharpe"]
        b = bootstrap_test(d.net - (0 if not lo else rf.reindex(d.index).fillna(0)), "sharpe", "greater",
                           n_boot=10000, periods_per_year=252)
        r["Sharpe 95% CI"] = f"[{b.ci[0]:.2f}, {b.ci[1]:.2f}]"
        r["p (Sharpe > 0)"] = b.p_value
        if s != "v0":
            t = paired_bootstrap_test(x[s].net, x["v0"].net, "sharpe", "greater", n_boot=10000,
                                      periods_per_year=252)
            r["Sharpe diff vs v0"], r["p (diff > 0)"] = t.estimate, t.p_value
        rows.append(dict(book=book, signal=name, **r))
    if lo:
        mk = (ds.panel.ff["Mkt-RF"] + rf).reindex(x["bag"].index)
        rows.append(dict(book=book, signal="Market (Mkt-RF + RF)", **performance(mk, rf)))
df = pd.DataFrame(rows)
df.to_csv(OUT / f"final_metrics{H}.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(4).to_string(index=False))
