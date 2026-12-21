"""Export the candidate alpha signals for the portfolio stage and run the timing checks on them.

Signals (dates x tickers, dev 2006-2015, cross-sectionally z-scored inside the universe) go to
``results/signals/<name>.parquet``. For each signal: the IC term structure (signal at t against the residual return
of day t+k, k = -5..10) and the delay profile (signal of t-d used for the decision of t), with the first-step test.

    python export_signals.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.alpha import build_alpha_panel
from eqdl.data import build_dataset
from eqdl.leakage.timing import delay_profile, first_step_test, ic_term_structure
from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

RES = JIAHENG_DIR / "results"
SIG = RES / "signals"
# name -> list of (score id, weight); the blend weights were chosen on the tuning years 2003-2005
SIGNALS = {
    # adopted deep alpha (Dec 20, 10:35): small MLP bagged over 20 moving-block bootstraps of the training days
    "dl_bag_w8": [("W_mlp_S2_w8_bag20", 1.0)],
    # previous deep alpha (Dec 20): small MLP and MLP-1024, 20 seeds each, equal weights chosen on the tuning years
    "dl_ens_w8": [("W_mlp_S2_w8_seed20", 0.5), ("W_mlp_S2_w8_h1024_seed20", 0.5)],
    "v2_ridge_rfridge_w8": [("bench_ridge_S2_w8", 0.25), ("bench_rfridge_S2_w8", 0.75)],
    "ridge_w8": [("bench_ridge_S2_w8", 1.0)],
    "rfridge_w8": [("bench_rfridge_S2_w8", 1.0)],
    "mlp_w8": [("W_mlp_S2_w8", 1.0)],
    "cnn_tf_w8": [("W_cnn_tf_S2_w8", 1.0)],
    "lgbm_w8": [("bench_lgbm_S2_w8", 1.0)],
}
LABELS = {"dl_bag_w8": "Bagged MLP (adopted)", "dl_ens_w8": "Deep ensemble", "mlp_w8": "MLP", "cnn_tf_w8": "CNN+TF",
          "v2_ridge_rfridge_w8": "Ridge + RF ridge (reference)"}
LABELS.pop("mlp_w8")
RENORM = {"dl_ens_w8"}                     # blends re-standardised within the day after weighting


def cs_z(s, mask):
    s = np.where(mask, s, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True)


def main():
    SIG.mkdir(parents=True, exist_ok=True)
    p = build_alpha_panel()
    ds = build_dataset()
    days = None
    frames = {}
    for name, parts in SIGNALS.items():
        z = sum(w * cs_z(np.load(RES / "dl" / f"scores_{i}.npy"), p.mask) for i, w in parts)
        if name in RENORM:
            z = cs_z(z, p.mask)
        if days is None:
            days = np.flatnonzero(np.isfinite(z).any(1))
        df = pd.DataFrame(z[days], index=p.dates[days], columns=p.tickers).astype("float32")
        df.to_parquet(SIG / f"{name}.parquet")
        frames[name] = df
    uni = ds.universe.reindex(index=frames["ridge_w8"].index, columns=p.tickers).fillna(False).astype(bool)
    resid = ds.resid.reindex(columns=p.tickers)
    label = ds.label_resid.reindex(columns=p.tickers)
    rows, prof = [], {}
    for name in LABELS:
        ts = ic_term_structure(frames[name], resid, uni)
        ts["signal"] = name
        rows.append(ts)
        dp = delay_profile(frames[name], label, uni)
        prof[name] = dp
        t = first_step_test(dp)
        print(name, "delay IC", dp.mean().round(4).to_dict(), "first-step p %.3f" % t.p_value, flush=True)
    term = pd.concat(rows)
    term.to_csv(RES / "diagnostics" / "ic_term_structure.csv")
    pd.concat({k: v.mean() for k, v in prof.items()}, axis=1).to_csv(RES / "diagnostics" / "delay_profile.csv")

    set_style()
    plot_timing(term, prof)


def plot_timing(term, prof):
    fig, axs = plt.subplots(1, 3, figsize=(10.0, 2.9))
    for k, name in enumerate(LABELS):
        t = term[term.signal == name]
        axs[0].plot(t.index, t["mean_ic"] * 100, "o-", ms=3, lw=1, color=CYCLE[k], label=LABELS[name])
        f = t[t.index >= 1]
        axs[1].errorbar(f.index + (k - 1.5) * 0.08, f["mean_ic"] * 100, yerr=1.96 * f["se"] * 100, fmt="o-", ms=3,
                        lw=1, capsize=1.5, color=CYCLE[k])
        m = prof[name].mean()
        axs[2].plot(m.index, m.values * 100, "o-", ms=3, lw=1, color=CYCLE[k])
    for ax in axs[:2]:
        ax.axvspan(1.5, 6.5, color="0.88", zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("Day k of the residual return (signal at day 0)")
    axs[0].set_ylabel("Mean daily rank IC (%)")
    axs[0].set_title("(a) IC term structure, k = -5 to 10")
    axs[0].legend(fontsize=6.5, loc="lower right")
    axs[1].set_title("(b) Forward days only (shaded: traded window)")
    axs[1].set_xlim(0.5, 10.5)
    axs[2].set_xlabel("Extra signal delay (trading days)")
    axs[2].set_ylabel("IC with the main label (%)")
    axs[2].set_title("(c) Delay profile")
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_timing_checks")


if __name__ == "__main__":
    main()
