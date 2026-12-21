"""Performance of the final books, same optimizer (kappa 2, FF5 neutral), costs and execution for every signal.
fig_dev: development period 2006 to 2015, growth of $1 net of costs, (a) long-short, (b) long-only and the market.
fig_holdout: (a) mean daily rank IC by year of the bagged MLP and v0, 2006 to 2020, 95% stationary block bootstrap
intervals for the bag, holdout shaded; (b) long-short and (c) long-only growth of $1 on the holdout 2016 to 2020."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.data import build_dataset
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
D = RES / "monetisation" / "daily"
ff = build_dataset().panel.ff
mkt = ff["Mkt-RF"] + ff["RF"]


def book(sig, lo, hold=False):
    h = "_holdout" if hold else ""
    return pd.read_parquet(D / f"opt_compare_ff5{h}_hl0_kappa2.0_neutralff5_signal{sig}_long_only{lo}.parquet").net


def grow(r):
    return (1 + r.fillna(0)).cumprod()


def panel(ax, series, title, ylab=True):
    for r, lab, c, ls in series:
        g = grow(r)
        ax.plot(g.index, g, ls, color=c, lw=1.0, label=lab)
    ax.axhline(1, color="black", lw=0.4)
    ax.set_title(title, pad=4)
    if ylab:
        ax.set_ylabel("Growth of \\$1, net")
    ax.legend(loc="upper left", handlelength=1.6)


# development
fig, axs = plt.subplots(1, 2, figsize=(141 * MM, 40 * MM), gridspec_kw=dict(wspace=0.22))
fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.12)
ls_b, ls_v = book("bag", False), book("v0", False)
panel(axs[0], [(ls_b, "Bagged MLP", ORANGE, "-"), (ls_v, "Baseline v0", GRAY, "--")], "(a) Long-short, FF5 neutral")
lo_b, lo_v = book("bag", True), book("v0", True)
panel(axs[1], [(lo_b, "Bagged MLP", ORANGE, "-"), (lo_v, "Baseline v0", GRAY, "--"),
               (mkt.reindex(lo_b.index), "Market", NAVY, ":")], "(b) Long-only", ylab=False)
for a in axs:
    a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(2))
    a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
save(fig, "fig_dev")


# holdout
def yearly(ic, seed):
    out = []
    for y, x in ic.groupby(ic.index.year):
        v = x.dropna().to_numpy()
        b = politis_white_block_length(v[:, None])
        m = v[stationary_bootstrap_indices(len(v), b, 2000, np.random.default_rng(seed + y))].mean(1)
        out.append((y, v.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)))
    return pd.DataFrame(out, columns=["year", "ic", "lo", "hi"]).set_index("year")


hic = pd.read_parquet(RES / "monetisation" / "holdout_ic.parquet")
dev_bag = pd.read_parquet(RES / "dl" / "ic_W_mlp_S2_w8_bag20.parquet")["ic"]
dev_v0 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
dev_v0.index = pd.to_datetime(dev_v0.index)
bag = yearly(pd.concat([dev_bag.loc["2006":"2015"], hic["bag"]]), 0)
v0 = pd.concat([dev_v0.loc["2006":"2015"], hic["v0"]]).groupby(lambda d: d.year).mean()
bag.to_csv(RES / "monetisation" / "ic_by_year_2006_2020.csv")

fig, axs = plt.subplots(1, 3, figsize=(141 * MM, 40 * MM), gridspec_kw=dict(wspace=0.36, width_ratios=[1.35, 1, 1]))
fig.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.17)
ax = axs[0]
ax.axvspan(2015.5, 2020.5, color=ORANGE, alpha=0.08, lw=0)
ax.errorbar(bag.index, bag.ic * 100, yerr=[(bag.ic - bag.lo) * 100, (bag.hi - bag.ic) * 100], fmt="o", ms=2.8,
            color=ORANGE, ecolor=ORANGE, elinewidth=0.6, capsize=1.5, label="Bagged MLP")
ax.plot(v0.index, v0 * 100, "D", ms=2.6, mfc="white", mec="black", mew=0.6, label="Baseline v0")
ax.axhline(0, color="black", lw=0.5)
ax.text(2018, -4.2, "holdout", ha="center", color=ORANGE, fontsize=6.6)
ax.set_xticks([2006, 2008, 2010, 2012, 2014, 2016, 2018, 2020], ["06", "08", "10", "12", "14", "16", "18", "20"])
ax.set_ylabel(r"Mean daily IC ($\times10^{-2}$)")
ax.set_ylim(-5, 13)
ax.legend(loc="upper left", handlelength=1.2, ncol=2, columnspacing=0.8)
ax.set_title("(a) IC by year", pad=4)
hb, hs, hv = book("bag", False, True), book("s1", False, True), book("v0", False, True)
panel(axs[1], [(hb, "Bagged MLP", ORANGE, "-"), (hs, "All features", NAVY, "-."), (hv, "v0", GRAY, "--")],
      "(b) Long-short, holdout")
axs[1].set_ylim(0.62, 1.16)
axs[1].legend(loc="lower left", handlelength=1.6, ncol=1, labelspacing=0.2)
lb = book("bag", True, True)
panel(axs[2], [(lb, "Bagged MLP", ORANGE, "-"), (mkt.reindex(lb.index), "Market", NAVY, ":")],
      "(c) Long-only, holdout", ylab=False)
for a in axs[1:]:
    a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(2))
    a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%y"))
save(fig, "fig_holdout")
print(bag.round(4))
