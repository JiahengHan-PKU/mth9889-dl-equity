"""Deep encoders on S2 with an 8-year rolling window, development period 2006 to 2015: mean daily rank IC with 95%
stationary block bootstrap intervals, ridge as a reference, v0 as a vertical line. One-sided p-values that the leader
beats each model are printed and saved to results/dl/encoder_table.csv."""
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
MODELS = [  # label, file, family, seeds
    ("MLP, width 32", "ic_W_mlp_S2_w8_seed20", "Feed-forward", 20),
    ("MLP, width 512", "ic_W_mlp_S2_w8_h512_seed20", "Feed-forward", 20),
    ("MLP, width 1024", "ic_W_mlp_S2_w8_h1024_seed20", "Feed-forward", 20),
    ("LSTM", "ic_W_lstm_S2_w8_seed20", "Recurrent", 20),
    ("GRU", "ic_W_gru_S2_w8_seed20", "Recurrent", 20),
    ("TCN", "ic_W_tcn_S2_w8_seed20", "Recurrent", 20),
    ("Neural ODE", "ic_W_gru_ode_S2_w8_seed20", "Recurrent", 20),
    ("Transformer", "ic_W_tf_S2_w8_seed20", "Attention", 20),
    ("CNN-Transformer", "ic_W_cnn_tf_S2_w8_seed20", "Attention", 20),
    ("MLP + GAT", "ic_B_gat_S2_w8", "Relational", 5),
    ("MLP + GCN", "ic_B_gcn_S2_w8", "Relational", 5),
    ("Ridge (reference)", "ic_bench_ridge_S2_w8", "Linear", 1),
]
COL = {"Feed-forward": ORANGE, "Recurrent": NAVY, "Attention": NAVY, "Relational": NAVY, "Linear": GRAY}


def load(f):
    s = pd.read_parquet(D / f"{f}.parquet")
    s = s["ic"] if "ic" in s else s.iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s.loc["2006-01-01":"2015-12-31"]


ics = {lab: load(f) for lab, f, _, _ in MODELS}
v0 = pickle.load(open(RES / "ladder" / "dev" / "R9.pkl", "rb"))["ic"]
v0.index = pd.to_datetime(v0.index)
v0 = v0.loc["2006-01-01":"2015-12-31"]
deep = [m for m in MODELS if m[2] != "Linear"]
leader = max(deep, key=lambda m: ics[m[0]].mean())[0]
rows = []
for lab, f, fam, seeds in MODELS:
    x = ics[lab].dropna()
    b = politis_white_block_length(x.to_numpy()[:, None])
    idx = stationary_bootstrap_indices(len(x), b, 10000, np.random.default_rng(0))
    reps = x.to_numpy()[idx].mean(1)
    lo, hi = np.quantile(reps, [0.025, 0.975])
    d = (ics[leader] - ics[lab]).dropna().to_numpy()
    if lab == leader:
        p = np.nan
    else:
        bd = politis_white_block_length(d[:, None])
        r = d[stationary_bootstrap_indices(len(d), bd, 10000, np.random.default_rng(1))].mean(1) - d.mean()
        p = (1 + (r >= d.mean()).sum()) / (1 + len(r))
    dv = (ics[lab] - v0).dropna().to_numpy()
    rv = dv[stationary_bootstrap_indices(len(dv), politis_white_block_length(dv[:, None]), 10000,
                                         np.random.default_rng(2))].mean(1) - dv.mean()
    p_v0 = (1 + (rv >= dv.mean()).sum()) / (1 + len(rv))
    rows.append(dict(model=lab, family=fam, seeds=seeds, ic=x.mean(), lo=lo, hi=hi, se=reps.std(),
                     icir=x.mean() / x.std() * np.sqrt(252), hit=(x > 0).mean(),
                     ic_2014_15=x.loc["2014-01-01":].mean(), p_vs_v0=p_v0, p_leader_better=p))
tab = pd.DataFrame(rows)
tab.to_csv(D / "encoder_table.csv", index=False)
print("leader", leader)
print(tab.round(4).to_string())

fig, ax = plt.subplots(figsize=(92 * MM, 58 * MM), layout="constrained")
y = 0
ticks, labels = [], []
prev = None
for _, r in tab.iterrows():
    if prev is not None and r.family != prev:
        y += 0.5
    prev = r.family
    col = COL[r.family]
    face = col if r.seeds >= 20 or r.family == "Linear" else "white"
    ax.errorbar(r.ic * 100, y, xerr=[[(r.ic - r.lo) * 100], [(r.hi - r.ic) * 100]], fmt="o", ms=3.4, color=col,
                mfc=face, elinewidth=1.1, capsize=1.8)
    ticks.append(y)
    labels.append(r.model)
    y += 1
ax.axvline(v0.mean() * 100, color=GRAY, lw=0.8, ls=(0, (3, 2)))
ax.text(v0.mean() * 100 - 0.05, -0.9, "v0", color=GRAY, fontsize=6.5, ha="right", va="center")
ax.axvline(0, color="black", lw=0.5)
ax.set_yticks(ticks, labels)
ax.set_ylim(y - 0.3, -1.4)
ax.set_xlabel(r"Mean daily rank IC ($\times 10^{-2}$)")
ax.tick_params(axis="y", labelsize=6.6)
save(fig, "fig_encoders")
