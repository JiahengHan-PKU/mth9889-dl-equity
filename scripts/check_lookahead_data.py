"""Truncation test of the daily data layer: scramble the future at several cut dates and compare the past."""
import pandas as pd

from eqdl.data import FF_COLS, build_dataset, forward_residual_return, forward_total_return, pit_universe
from eqdl.data import realized_residual, rolling_ff5_betas
from eqdl.leakage import truncation_test
from eqdl.paths import JIAHENG_DIR

ds = build_dataset()
p = ds.panel
frames = {"total_return": p.total_return, "ff": p.ff, "dollar_volume": p.dollar_volume,
          "has_price": p.has_price.astype(float)}


def known_at_close(total_return, ff, dollar_volume, has_price):
    ex = total_return.sub(ff["RF"], axis=0)
    L = rolling_ff5_betas(ex, ff[FF_COLS])
    return {"universe": pit_universe(dollar_volume, has_price.astype(bool)).astype(float),
            "beta_mkt": L.beta_frame(0), "resid_vol": L.resid_vol,
            "realized_residual": realized_residual(ex, ff[FF_COLS], L)}


def labels(total_return, ff, dollar_volume, has_price):
    ex = total_return.sub(ff["RF"], axis=0)
    L = rolling_ff5_betas(ex, ff[FF_COLS])
    return {"label_residual_5d": forward_residual_return(ex, ff[FF_COLS], L, 1, 5),
            "label_total_5d": forward_total_return(total_return, 1, 5)}


cuts = pd.to_datetime(["2002-06-28", "2006-01-03", "2008-09-15", "2012-03-30", "2016-01-04", "2019-12-31"])
table = pd.concat([truncation_test(known_at_close, frames, cuts, lead=0).assign(lead=0),
                   truncation_test(labels, frames, cuts, lead=6).assign(lead=6),
                   truncation_test(labels, frames, cuts, lead=5).assign(lead=5)], ignore_index=True)
out = JIAHENG_DIR / "results" / "lookahead_data_layer.csv"
table.to_csv(out, index=False)
summary = table.groupby(["output", "lead"]).agg(cuts=("cut", "size"), passed=("passed", "sum"),
                                                 changed_cells=("changed_cells", "sum"),
                                                 max_abs_change=("max_abs_change", "max"))
print(summary.to_string())
