"""First-step test of the delay profile for the exported signals, saved to a file (export_signals.py only printed it).

    python first_step_tests.py
"""
import pandas as pd

from eqdl.data import build_dataset
from eqdl.leakage.timing import delay_profile, first_step_test
from eqdl.paths import JIAHENG_DIR
from export_signals import LABELS

SIG = JIAHENG_DIR / "results" / "signals"


def main():
    ds = build_dataset()
    rows = []
    for name in LABELS:
        s = pd.read_parquet(SIG / f"{name}.parquet")
        uni = ds.universe.reindex(index=s.index, columns=s.columns).fillna(False).astype(bool)
        dp = delay_profile(s, ds.label_resid.reindex(columns=s.columns), uni)
        t = first_step_test(dp)
        rows.append({"signal": name, "ic_delay0": dp.mean().iloc[0], "ic_delay1": dp.mean().iloc[1],
                     "first_step_drop": t.estimate, "p_value": t.p_value})
    df = pd.DataFrame(rows)
    df.to_csv(JIAHENG_DIR / "results" / "diagnostics" / "first_step_tests.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
