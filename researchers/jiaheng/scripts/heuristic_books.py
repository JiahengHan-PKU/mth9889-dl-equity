"""Heuristic books without the optimiser, for the forecast-to-position ablation: rank-weighted and top/bottom decile
(equal weights), both dollar, beta and sector neutral with gross 2, held as 5 daily tranches or rebalanced daily.
Costs as in ls_grid.py at AUM $10M, Y = 1. Output results/monetisation/heuristic_books.csv."""
import numpy as np
import pandas as pd

from ls_grid import RES, book_costs, load, summarise, targets

d = load()
q = d["sig"].where(d["uni"]).rank(axis=1, pct=True)
dec = pd.DataFrame(np.where(q > 0.9, 1.0, np.where(q < 0.1, -1.0, np.where(q.notna(), 0.0, np.nan))),
                   q.index, q.columns)
rows = []
for name, s in (("rank", d["sig"]), ("decile", dec)):
    T = targets(s, d["uni"], d["beta"], d["sector"])
    for L in (1, 5):
        rows.append(summarise(book_costs(T, d, L, 1e7, 1.0, "lit", 0.5, 50.0), book=name, L=L))
df = pd.DataFrame(rows)
df.to_csv(RES / "monetisation" / "heuristic_books.csv", index=False)
print(df[["book", "L", "sharpe_gross", "sharpe_net", "sharpe_net_lo", "sharpe_net_hi", "ann_net", "turnover_per_year"]]
      .round(3).to_string(index=False))
