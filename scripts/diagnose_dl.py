"""Why do the deep encoders not beat ridge? Diagnostic figures and tables from the saved scores and the registry.

Figures in ``figures/overnight/`` and tables in ``results/diagnostics/``. Missing inputs are skipped, so the script
can be rerun as the queue fills in.

    python diagnose_dl.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.alpha import build_alpha_panel, ic_series
from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style
from eqdl.stats import bootstrap_test, paired_bootstrap_test

RES = JIAHENG_DIR / "results"
DL = RES / "dl"
OUT = RES / "diagnostics"
FIG = JIAHENG_DIR / "figures" / "overnight"
NAMES = {"mlp": "MLP", "lstm": "LSTM", "gru": "GRU", "tcn": "TCN", "cnn_tf": "CNN+TF", "tf": "Temporal TF",
         "gru_ode": "GRU-ODE", "ridge": "Ridge", "rfridge": "RF ridge", "lgbm": "LightGBM"}


def ic(i):
    f = DL / f"ic_{i}.parquet"
    if not f.exists():
        return None
    s = pd.read_parquet(f)["ic"].dropna()
    return s if len(s) > 100 else None


def fig_tune_vs_dev(reg):
    a = reg[reg.id.str.match(r"^(A_.*_S2|bench_(ridge|rfridge|lgbm)_S2)$")].copy()
    a["fam"] = a.candidate.map(NAMES)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    for _, r in a.iterrows():
        deep = r.id.startswith("A_")
        ax.scatter(r.tune_ic * 100, r.dev_ic * 100, s=36, color=CYCLE[0] if deep else CYCLE[1],
                   marker="o" if deep else "s", zorder=3)
        off = {"CNN+TF": (-8, -11), "MLP": (5, 4), "Temporal TF": (-7, 5), "GRU": (5, 4)}.get(r.fam, (5, 3))
        ax.annotate(r.fam, (r.tune_ic * 100, r.dev_ic * 100), xytext=off, textcoords="offset points", fontsize=7,
                    ha="right" if off[0] < 0 else "left")
    ax.scatter([], [], color=CYCLE[0], marker="o", label="deep encoder (Optuna, 24 trials)")
    ax.scatter([], [], color=CYCLE[1], marker="s", label="non-deep benchmark")
    rho = np.corrcoef(a.tune_ic, a.dev_ic)[0, 1]
    ax.set_xlabel("Tuning-year IC, 2003-2005 (%)")
    ax.set_ylabel("Development IC, 2006-2015 (%)")
    ax.set_title(f"Validation winners are not test winners (corr {rho:.2f})")
    ax.legend(loc="lower left", fontsize=7)
    save_figure(fig, FIG / "fig_diag_tune_vs_dev")
    a[["id", "fam", "n_params", "tune_ic", "dev_ic"]].to_csv(OUT / "tune_vs_dev.csv", index=False)


def fig_learning_curve():
    rows = []
    for model, ids in {"Ridge": ["bench_ridge_S2_w3", "bench_ridge_S2", "bench_ridge_S2_w8", "bench_ridge_S2_w50"],
                       "MLP": ["W_mlp_S2_w3", "A_mlp_S2", "W_mlp_S2_w8", "W_mlp_S2_w50"],
                       "MLP, width 1024": ["W_mlp_S2_w3_h1024", "W_mlp_S2_w5_h1024", "W_mlp_S2_w8_h1024",
                                           "W_mlp_S2_w50_h1024"],
                       "CNN+TF": ["W_cnn_tf_S2_w3", "A_cnn_tf_S2", "W_cnn_tf_S2_w8", "W_cnn_tf_S2_w50"],
                       "GRU": ["W_gru_S2_w3", "A_gru_S2", "W_gru_S2_w8", "W_gru_S2_w50"],
                       "RF ridge": [None, "bench_rfridge_S2", "bench_rfridge_S2_w8", "bench_rfridge_S2_w50"],
                       }.items():
        for w, i in zip((3, 5, 8, 15), ids):
            s = ic(i) if i else None
            if s is not None:
                r = bootstrap_test(s, "mean", n_boot=2000, seed=0)
                rows.append({"model": model, "years": w, "ic": r.estimate, "lo": r.ci[0], "hi": r.ci[1], "id": i})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for k, (m, g) in enumerate(t.groupby("model", sort=False)):
        x = g.years + (k - 2.5) * 0.11
        ax.errorbar(x, g.ic * 100, yerr=[(g.ic - g.lo) * 100, (g.hi - g.ic) * 100], marker="o", ms=4, capsize=2,
                    lw=1.2, color=CYCLE[k], label=m)
    ax.set_xticks([3, 5, 8, 15], ["3", "5", "8", "expanding\n(8 to 17)"])
    ax.set_xlabel("Training window (years)")
    ax.set_ylabel("Development IC (%)")
    ax.set_title("Learning curve: IC against training data")
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, FIG / "fig_diag_learning_curve")


def fig_capacity(reg):
    hid = {8: "W_mlp_S2_w8_h8", 16: "W_mlp_S2_w8_h16", 32: "W_mlp_S2_w8", 64: "W_mlp_S2_w8_h64",
           128: "W_mlp_S2_w8_h128", 256: "W_mlp_S2_w8_h256", 512: "W_mlp_S2_w8_h512"}
    r = reg.set_index("id")
    t = pd.DataFrame([{"hidden": h, "n_params": r.loc[i, "n_params"], "dev_ic": r.loc[i, "dev_ic"]}
                      for h, i in hid.items() if i in r.index])
    rf = RES / "modules" / "rf_curve.csv"
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    if len(t):
        axs[0].plot(t.n_params, t.dev_ic * 100, "o-", color=CYCLE[0], label="MLP, width 8 to 512")
        ridge = r.loc["bench_ridge_S2_w8", "dev_ic"] if "bench_ridge_S2_w8" in r.index else np.nan
        axs[0].axhline(ridge * 100, color=CYCLE[1], ls="--", lw=1, label="ridge")
        axs[0].set_xscale("log")
        axs[0].set_xlabel("Parameters")
        axs[0].set_ylabel("Development IC (%)")
        axs[0].set_title("(a) MLP capacity")
        axs[0].legend(fontsize=7)
        t.to_csv(OUT / "capacity_mlp.csv", index=False)
    if rf.exists():
        c = pd.read_csv(rf)
        for k, (lam, g) in enumerate(c.groupby("lam")):
            axs[1].errorbar(g.width, g.dev_ic * 100, yerr=g.ic_sd_seeds * 100, marker="o", ms=3, capsize=2,
                            color=CYCLE[k], label=f"penalty {lam:g}")
        axs[1].set_xscale("log")
        axs[1].set_xlabel("Random features")
        axs[1].set_title("(b) Random-feature ridge complexity")
        axs[1].legend(fontsize=7)
    save_figure(fig, FIG / "fig_diag_capacity")


def orthogonal_and_regimes(p):
    pairs = [("bench_ridge_S2_w8", "W_mlp_S2_w8"), ("bench_ridge_S2", "A_mlp_S2"), ("bench_ridge_S2", "A_gru_S2"),
             ("bench_ridge_S2", "A_cnn_tf_S2"), ("bench_ridge_S2", "bench_lgbm_S2")]
    rows, by_year = [], {}
    days = None
    for a, b in pairs:
        fa, fb = DL / f"scores_{a}.npy", DL / f"scores_{b}.npy"
        if not (fa.exists() and fb.exists()):
            continue
        A, B = np.load(fa), np.load(fb)
        if days is None:
            days = np.flatnonzero(np.isfinite(A).any(1))
        res = np.full_like(B, np.nan)
        corr = []
        for d in days:
            m = p.mask[d] & np.isfinite(A[d]) & np.isfinite(B[d])
            if m.sum() < 20:
                continue
            x, y = A[d, m] - A[d, m].mean(), B[d, m] - B[d, m].mean()
            corr.append(np.corrcoef(x, y)[0, 1])
            res[d, m] = y - (x @ y) / (x @ x) * x
        ic_res = ic_series(np.nan_to_num(res), p.y, p.mask, p.dates, days, device="cpu")
        t = bootstrap_test(ic_res, "mean", n_boot=2000, seed=0)
        rows.append({"base": a, "deep": b, "score_corr": np.mean(corr), "ic_base": ic(a).mean(),
                     "ic_deep": ic(b).mean(), "ic_deep_orth": t.estimate, "p_orth": t.p_value})
        d = (ic(a) - ic(b)).dropna()
        by_year[f"{a} - {b}"] = d.groupby(d.index.year).mean()
    pd.DataFrame(rows).to_csv(OUT / "orthogonal.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())
    if not by_year:
        return
    yr = pd.DataFrame(by_year)
    yr.to_csv(OUT / "ic_gap_by_year.csv")
    # market-volatility regimes: trailing 21-day realised vol of the market factor, terciles over the dev period
    ff = build_dataset().panel.ff
    mkt = (ff["Mkt-RF"] if "Mkt-RF" in ff else ff.iloc[:, 0]).rolling(21).std().shift(1)
    key = "bench_ridge_S2 - A_mlp_S2"
    if key in by_year:
        d = (ic("bench_ridge_S2") - ic("A_mlp_S2")).dropna()
        reg = pd.qcut(mkt.reindex(d.index), 3, labels=["low vol", "mid vol", "high vol"])
        g = pd.DataFrame({"gap": d, "reg": reg, "ridge": ic("bench_ridge_S2"), "mlp": ic("A_mlp_S2")}).groupby("reg")
        g.mean().to_csv(OUT / "ic_by_vol_regime.csv")
        print(g.mean().round(4))
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    w = 0.8 / yr.shape[1]
    for k, c in enumerate(yr.columns):
        ax.bar(yr.index + (k - (yr.shape[1] - 1) / 2) * w, yr[c] * 100, width=w, color=CYCLE[k], label=c)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Year")
    ax.set_ylabel("IC gap, base minus deep (%)")
    ax.set_title("Where the ridge advantage comes from")
    ax.legend(fontsize=6)
    save_figure(fig, FIG / "fig_diag_gap_by_year")


def seeds_table(reg):
    r = reg.set_index("id")
    ids = {1: "W_mlp_S2_w8_seed1", 5: "W_mlp_S2_w8", 10: "W_mlp_S2_w8_seed10", 20: "W_mlp_S2_w8_seed20"}
    t = pd.DataFrame([{"seeds": k, "dev_ic": r.loc[i, "dev_ic"]} for k, i in ids.items() if i in r.index])
    t.to_csv(OUT / "seeds.csv", index=False)
    print(t)


def subperiods():
    ids = ["bench_ridge_S2_w8", "bench_rfridge_S2_w8", "blend_w8_ridge+rfridge", "bench_lgbm_S2_w8", "W_mlp_S2_w8",
           "W_mlp_S2_w8_h1024", "W_cnn_tf_S2_w8", "W_gru_S2_w8", "W_lstm_S2_w8", "W_tcn_S2_w8", "W_tf_S2_w8",
           "W_gru_ode_S2_w8"]
    rows = []
    for i in ids:
        s = ic(i)
        if s is None:
            continue
        row = {"id": i}
        for lab, (a, b) in {"2006-2010": ("2006", "2010"), "2011-2015": ("2011", "2015")}.items():
            r = bootstrap_test(s[a:b], "mean", n_boot=2000, seed=0)
            row[lab], row[lab + " p"] = r.estimate, r.p_value
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "subperiods.csv", index=False)
    print(t.round(4).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    set_style()
    reg = pd.read_csv(RES / "registry.csv").drop_duplicates("id", keep="last")
    fig_tune_vs_dev(reg)
    fig_learning_curve()
    fig_capacity(reg)
    seeds_table(reg)
    subperiods()
    orthogonal_and_regimes(build_alpha_panel())


if __name__ == "__main__":
    main()
