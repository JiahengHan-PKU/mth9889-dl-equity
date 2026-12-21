"""The adopted alpha, development period 2006 to 2015: (a) the adoption path from v0 to the bagged small MLP, mean
daily rank IC with 95% stationary block bootstrap intervals and the one-sided paired p-value of each step against the
previous one; (b) placebo, the development IC of the bagged MLP trained on labels permuted across stocks within each
day (100 runs), against the IC with the real labels. Saved to results/dl/ladder_table.csv."""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results"
D = RES / "dl"
STEPS = [("v0", None), ("S2 + small MLP", "A_mlp_S2"), ("8-year window", "W_mlp_S2_w8"),
         ("20 seeds", "W_mlp_S2_w8_seed20"), ("Bagging", "W_mlp_S2_w8_bag20")]


def load(f):
    if f is None:
        s = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
    else:
        s = pd.read_parquet(D / f"ic_{f}.parquet")["ic"]
    s.index = pd.to_datetime(s.index)
    return s.loc["2006-01-01":"2015-12-31"].dropna()


def boot(x, seed):
    b = politis_white_block_length(x[:, None])
    return x[stationary_bootstrap_indices(len(x), b, 10000, np.random.default_rng(seed))].mean(1)


def p_better(a, b):
    d = (a - b).dropna().to_numpy()
    r = boot(d, 1) - d.mean()
    return (1 + (r >= d.mean()).sum()) / (1 + len(r))


ics = [load(f) for _, f in STEPS]
rows = []
for k, ((lab, f), x) in enumerate(zip(STEPS, ics)):
    lo, hi = np.quantile(boot(x.to_numpy(), 0), [0.025, 0.975])
    rows.append(dict(step=lab, run=f, ic=x.mean(), lo=lo, hi=hi,
                     p_vs_previous=p_better(x, ics[k - 1]) if k else np.nan,
                     p_vs_v0=p_better(x, ics[0]) if k else np.nan))
tab = pd.DataFrame(rows)
tab.to_csv(D / "ladder_table.csv", index=False)
print(tab.round(4).to_string())
pl = pd.Series([pd.read_parquet(f)["ic"].mean() for f in sorted((D / "placebo").glob("ic_P_A_mlp_S2_w8_bag20_*.parquet"))])
real = tab.ic.iloc[-1]
p_pl = (1 + (pl >= real).sum()) / (1 + len(pl))
print("placebo n", len(pl), "mean", pl.mean(), "sd", pl.std(), "max", pl.max(), "p", p_pl)

fig, ax = plt.subplots(1, 2, figsize=(122 * MM, 46 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[1.45, 1]))
a = ax[0]
x = np.arange(len(tab))
col = [GRAY] + [NAVY] * (len(tab) - 2) + [ORANGE]
a.bar(x, tab.ic * 100, 0.62, color=col, alpha=0.9)
a.errorbar(x, tab.ic * 100, yerr=[(tab.ic - tab.lo) * 100, (tab.hi - tab.ic) * 100], fmt="none", ecolor="black",
           elinewidth=0.7, capsize=1.8)
for i, r in tab.iterrows():
    a.text(i, r.hi * 100 + 0.12, f"{r.ic * 100:.2f}", ha="center", fontsize=6.2, color=col[i] if i else GRAY,
           fontweight="bold" if i == len(tab) - 1 else "normal")
    if i:
        pv = r.p_vs_previous
        a.text(i - 0.5, -0.55, f"$p$ = {pv:.3f}" if pv < 0.1 else f"$p$ = {pv:.2f}", ha="center", fontsize=5.8,
               color=ORANGE if pv < 0.05 else GRAY)
a.set_xticks(x, [s.replace(" + ", " +\n").replace("-year ", "-year\n") for s in tab.step], fontsize=6.2)
a.set_ylim(-0.9, 4.6)
a.axhline(0, color="black", lw=0.5)
a.set_ylabel(r"Mean daily rank IC ($\times 10^{-2}$)")
a.set_title("(a) Adoption path", fontsize=7, loc="left")
a = ax[1]
a.hist(pl * 100, bins=np.arange(-2.2, 2.3, 0.2), color=LIGHT, edgecolor=GRAY, linewidth=0.4)
a.axvline(real * 100, color=ORANGE, lw=1.4)
a.text(real * 100 - 0.08, a.get_ylim()[1] * 0.92, f"real labels\n{real * 100:.2f}", color=ORANGE, fontsize=6.2,
       ha="right", va="top")
a.text(-2.1, a.get_ylim()[1] * 0.92, f"100 placebos\nmax {pl.max() * 100:.2f}", color=GRAY, fontsize=6.2, va="top")
a.set_xlim(-2.3, 3.3)
a.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
a.set_ylabel("Runs")
a.set_title("(b) Placebo with shuffled labels", fontsize=7, loc="left")
save(fig, "fig_checks")
