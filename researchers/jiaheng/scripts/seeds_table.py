"""Seed ensembles: every deep encoder at 8 years with 5 and 20 seeds, against the random-feature ridge.

    python seeds_table.py
"""
import pandas as pd

from compare_module import load_ic
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import paired_bootstrap_test

MODELS = {"mlp": "MLP", "mlp_h512": "MLP, width 512", "mlp_h1024": "MLP, width 1024", "lstm": "LSTM", "gru": "GRU",
          "tcn": "TCN", "cnn_tf": "CNN+TF", "tf": "Temporal TF", "gru_ode": "GRU-ODE"}


def ids(m):
    if m.startswith("mlp_h"):
        return f"W_mlp_S2_w8_{m[4:]}", f"W_mlp_S2_w8_{m[4:]}_seed20"
    return f"W_{m}_S2_w8", f"W_{m}_S2_w8_seed20"


def main():
    ref = load_ic("bench_rfridge_S2_w8")
    rows = []
    for m, lab in MODELS.items():
        a5, a20 = (load_ic(i) for i in ids(m))
        x, r = a20.align(ref, join="inner")
        t = paired_bootstrap_test(r, x, "mean", alternative="greater", n_boot=5000, seed=0)
        s = paired_bootstrap_test(*a20.align(a5, join="inner"), "mean", alternative="two-sided", n_boot=5000, seed=0)
        rows.append({"model": lab, "ic_5_seeds": a5.mean(), "ic_20_seeds": a20.mean(), "gain_20_vs_5": s.estimate,
                     "p_20_vs_5": s.p_value, "rfridge_minus_20": t.estimate, "p_rfridge_better": t.p_value})
    df = pd.DataFrame(rows)
    df.to_csv(JIAHENG_DIR / "results" / "modules" / "seeds20_w8.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
