"""Decision table for one module: candidates' daily IC on common dev days, leader, ties and the adopted choice.

Replacement rule: the leader is the candidate with the highest mean daily IC; a candidate ties when the one-sided
paired block-bootstrap test "leader better" has p >= 0.05; among the leader and its ties the simplest (first in
the ``--ids`` order) is adopted. Addition rule (``--add BASE``): a candidate is adopted when the one-sided test
"candidate better than BASE" has p < 0.10.

    python compare_module.py --name moduleA --ids R9 bench_ridge_S2 A_mlp_S2 A_lstm_S2 ...
"""
import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import save_figure, set_style
from eqdl.stats import bootstrap_test, paired_bootstrap_test

RES = JIAHENG_DIR / "results"


def load_ic(i: str) -> pd.Series:
    if i == "R9":
        return pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"].rename("R9")
    return pd.read_parquet(RES / "dl" / f"ic_{i}.parquet")["ic"].rename(i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ids", nargs="+", required=True, help="candidates, simplest first")
    ap.add_argument("--add", default=None, help="base id for the addition rule")
    ap.add_argument("--labels", nargs="*", default=None)
    args = ap.parse_args()
    ics = pd.concat([load_ic(i) for i in args.ids], axis=1).dropna()
    rows = []
    for i in args.ids:
        r = bootstrap_test(ics[i], "mean", n_boot=5000, seed=1, label=i)
        rows.append({"id": i, "ic": r.estimate, "ci_low": r.ci[0], "ci_high": r.ci[1], "p_ic": r.p_value,
                     "block": r.block_length})
    t = pd.DataFrame(rows).set_index("id")
    leader = t.ic.idxmax()
    for i in args.ids:
        if i != leader:
            r = paired_bootstrap_test(ics[leader], ics[i], "mean", alternative="greater", n_boot=5000, seed=2)
            t.loc[i, "gap_to_leader"], t.loc[i, "p_leader_better"] = r.estimate, r.p_value
        if args.add and i != args.add:
            r = paired_bootstrap_test(ics[i], ics[args.add], "mean", alternative="greater", n_boot=5000, seed=3)
            t.loc[i, "gain_vs_base"], t.loc[i, "p_gain"] = r.estimate, r.p_value
    t["tie_with_leader"] = (t.index == leader) | (t.get("p_leader_better", np.nan) >= 0.05)
    t["n_days"] = len(ics)
    adopted = next(i for i in args.ids if t.loc[i, "tie_with_leader"])
    if args.add:
        gains = t[(t.index != args.add) & (t.p_gain < 0.10)]
        adopted = gains.ic.idxmax() if len(gains) else args.add
    t["adopted"] = t.index == adopted
    out = RES / "modules"
    out.mkdir(exist_ok=True)
    t.to_csv(out / f"{args.name}.csv")
    print(t.round(4).to_string())
    print("adopted:", adopted)

    set_style()
    lab = args.labels or args.ids
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(t), 2.8))
    x = np.arange(len(t))
    col = ["#c44e52" if a else ("#4c72b0" if tie else "#9a9a9a") for a, tie in zip(t.adopted, t.tie_with_leader)]
    ax.bar(x, t.ic * 100, color=col, width=0.65)
    ax.errorbar(x, t.ic * 100, yerr=[(t.ic - t.ci_low) * 100, (t.ci_high - t.ic) * 100], fmt="none", ecolor="k",
                capsize=2.5, lw=0.8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, lab, rotation=30, ha="right")
    ax.set_ylabel("Mean daily rank IC (%)")
    ax.set_title(f"{args.name}: out-of-sample IC, dev 2006-2015")
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / f"fig_{args.name}")


if __name__ == "__main__":
    main()
