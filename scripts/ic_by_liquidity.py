"""Where does the alpha live? Daily rank IC within liquidity terciles and after removing sector means.

Liquidity: trailing 20-day mean dollar volume at day t (known at the close of t), ranked within the PIT top-100
universe into terciles of about 33 names. Sector-neutral IC: the signal is demeaned within each sector every day
before the rank IC is taken, so sector bets are removed. Output: ``results/diagnostics/ic_by_liquidity.csv``.

    python ic_by_liquidity.py
"""
import pickle

import numpy as np
import pandas as pd

from eqdl.data import build_dataset
from eqdl.evaluation import daily_rank_ic
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import bootstrap_test

RES = JIAHENG_DIR / "results"
NAMES = {"dl_bag_w8": "Bagged MLP", "dl_ens_w8": "Deep ensemble", "v2_ridge_rfridge_w8": "v2", "rfridge_w8": "RF ridge", "ridge_w8": "Ridge", "mlp_w8": "MLP",
         "cnn_tf_w8": "CNN+TF", "lgbm_w8": "LightGBM"}


def main():
    ds = build_dataset()
    sigs = {lab: pd.read_parquet(RES / "signals" / f"{n}.parquet") for n, lab in NAMES.items()}
    idx, cols = sigs["v2"].index, sigs["v2"].columns
    r9 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["scores"]
    sigs = {"v0 (R9)": r9.reindex(index=idx, columns=cols), **sigs}
    uni = ds.universe.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    label = ds.label_resid.reindex(index=idx, columns=cols)
    dv = ds.panel.dollar_volume.rolling(20, min_periods=10).mean().reindex(index=idx, columns=cols)
    liq = dv.where(uni).rank(axis=1, pct=True)
    groups = {"low liquidity": uni & (liq <= 1 / 3), "mid liquidity": uni & (liq > 1 / 3) & (liq <= 2 / 3),
              "high liquidity": uni & (liq > 2 / 3), "all": uni}
    sector = ds.panel.sector.reindex(cols) if isinstance(ds.panel.sector, pd.Series) else None
    rows = []
    for name, s in sigs.items():
        for g, m in groups.items():
            ic = daily_rank_ic(s, label, m, min_names=20).dropna()
            t = bootstrap_test(ic, "mean", n_boot=3000, seed=0)
            rows.append({"signal": name, "group": g, "ic": ic.mean(), "p": t.p_value, "n_days": len(ic)})
        if sector is not None:
            sw = s.where(uni)
            neutral = sw.T.groupby(sector.values).transform(lambda x: x - x.mean()).T
            ic = daily_rank_ic(neutral, label, uni, min_names=20).dropna()
            t = bootstrap_test(ic, "mean", n_boot=3000, seed=0)
            rows.append({"signal": name, "group": "sector neutral", "ic": ic.mean(), "p": t.p_value, "n_days": len(ic)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "diagnostics" / "ic_by_liquidity.csv", index=False)
    print(df.pivot_table(index="signal", columns="group", values="ic", sort=False).round(4).to_string())
    print(df.pivot_table(index="signal", columns="group", values="p", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
