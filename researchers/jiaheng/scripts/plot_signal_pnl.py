"""Figure: cumulative net return of the signal-level books (output of signal_longshort.py)."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import CYCLE, save_figure, set_style

R = JIAHENG_DIR / "results" / "pnl"
LAB = {"v0_R9": "v0 (ladder R9)", "v2_ridge_rfridge_w8": "v2 (ridge + RF ridge)", "ridge_w8": "Ridge",
       "mlp_w8": "MLP", "cnn_tf_w8": "CNN+TF"}


def main():
    s = pd.read_parquet(R / "signal_longshort_returns.parquet")
    t = pd.read_csv(R / "signal_longshort.csv")
    set_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for j, book in enumerate(["active long-only", "long-short"]):
        for k, (n, lab) in enumerate(LAB.items()):
            r = s[f"{n}|{book}"]
            sh = t[(t.signal == n) & (t.book == book)].sharpe.iloc[0]
            sr = [t[(t.signal == n) & (t.book == b)].sharpe.iloc[0] for b in ("active long-only", "long-short")]
            axs[j].plot(r.index, r.cumsum() * 100, lw=1.1 if n.startswith("v") else 0.8, color=CYCLE[k],
                        label=f"{lab}  ({sr[0]:.2f} / {sr[1]:.2f})" if j == 0 else None)
        axs[j].axhline(0, color="k", lw=0.6)
        axs[j].set_ylabel("Cumulative net return (%)")
        axs[j].xaxis.set_major_locator(mdates.YearLocator(2))
        axs[j].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axs[0].set_title("(a) Top quintile minus equal-weight universe")
    axs[1].set_title("(b) Top minus bottom quintile, dollar neutral")
    fig.legend(loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.text(0.5, -0.19, "In brackets: net Sharpe ratio of book (a) / book (b)", ha="center", fontsize=7)
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_signal_pnl")


if __name__ == "__main__":
    main()
