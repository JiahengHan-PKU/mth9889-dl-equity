"""Baseline before (R0) and after the repairs (R9): forecast skill and net growth of one dollar, 2006 to 2015."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save

RES = Path(__file__).resolve().parents[2] / "results"
RAW = Path(__file__).resolve().parents[4] / "data" / "raw"
st = pd.read_csv(RES / "ladder" / "dev" / "rung_stats.csv")
st = st[(st.objective == "max_sharpe") & st.rung.isin([0, 9])].set_index("rung")
ret = {r: pickle.load(open(RES / "ladder" / "dev" / f"R{r}.pkl", "rb"))["returns"]["max_sharpe"] for r in (0, 9)}
ff = pd.read_csv(RAW / "FamaFrench_5_Factors_daily_returns.csv", index_col=0, parse_dates=True)
start, end = max(s.index.min() for s in ret.values()), min(s.index.max() for s in ret.values())
mkt = (ff["Mkt-RF"] + ff["RF"]).loc[start:end]
if mkt.abs().max() > 1:
    mkt = mkt / 100

fig, (a, m, b) = plt.subplots(1, 3, figsize=(140 * MM, 40 * MM), layout="constrained",
                             gridspec_kw={"width_ratios": [1.0, 0.5, 1.0]})
lab = {0: "Baseline", 9: "Repaired"}
col = {0: NAVY, 9: ORANGE}
ics = {r: pickle.load(open(RES / "ladder" / "dev" / f"R{r}.pkl", "rb"))["ic"] for r in (0, 9)}
win = {0: 52, 9: 252}
for r in (0, 9):
    s = st.loc[r]
    ic = ics[r].dropna()
    ic.index = pd.to_datetime(ic.index)
    a.plot(ic.rolling(win[r]).mean() * 100, color=col[r], lw=1.0, label=lab[r])
a.axhline(0, color="black", lw=0.5)
a.set_ylabel(r"Rank IC ($\times 10^{-2}$)")
a.legend(loc="upper left", fontsize=6.3)
a.set_ylim(-8, 11)
a.set_title("(a) One-year rolling IC")

for k, r in enumerate((9, 0)):
    s_ = st.loc[r]
    m.errorbar(s_.ic * 100, k, xerr=[[(s_.ic - s_.ic_lo) * 100], [(s_.ic_hi - s_.ic) * 100]], fmt="o", ms=4,
               color=col[r], ecolor=col[r], elinewidth=1.4, capsize=2.5)
    m.text(s_.ic * 100, k + 0.22, f"{lab[r]}, $p = {s_.ic_p:.3f}$", ha="center", va="bottom", fontsize=6.5, color=col[r])
m.axvline(0, color="black", lw=0.6)
m.set_yticks([])
m.spines["left"].set_visible(False)
m.set_ylim(-0.6, 1.8)
m.set_xlim(-2.4, 3.2)
m.set_xlabel(r"Mean rank IC ($\times 10^{-2}$)")
m.set_title("(b) Mean IC")

for r in (0, 9):
    s = ret[r].loc[start:end]
    st_r = st.loc[r]
    b.plot((1 + s).cumprod(), color=col[r], lw=1.0,
           label=f"{lab[r]}, Sharpe {st_r.sharpe:.2f}")
b.plot((1 + mkt).cumprod(), color=GRAY, lw=0.8, ls=(0, (3, 2)), label="Market, Sharpe 0.40")
b.set_yscale("log")
b.set_yticks([0.5, 1, 2, 3], ["0.5", "1", "2", "3"])
b.minorticks_off()
b.set_ylabel(r"Growth of \$1")
b.legend(loc="upper left", fontsize=6.3)
b.set_title(r"(c) Growth of \$1, net of costs")
import matplotlib.dates as mdates
for ax in (a, b):
    ax.set_xlim(pd.Timestamp("2006-01-01"), pd.Timestamp("2016-01-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "fig_repair")
