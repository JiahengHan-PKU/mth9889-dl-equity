"""Feature importance, development period 2006 to 2015 (from scripts/feature_importance.py): (a) permutation
importance of the small MLP, the IC drop when one feature is shuffled across the day's stocks, for the 12 most
important features; (b) for the feature-attention encoder (FT-Transformer feature branch), mean attention weight of each
feature against its permutation importance, with the Spearman correlation."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from deckstyle import GRAY, MM, NAVY, ORANGE, save
from eqdl.paths import JIAHENG_DIR

G = JIAHENG_DIR / "results" / "diagnostics"
m = pd.read_csv(G / "feature_importance.csv")
m = m[m.model == "MLP (small)"].sort_values("ic_drop_total", ascending=False)
f = pd.read_csv(G / "feature_importance_fattn.csv").dropna(subset=["attn"])
rho_attn = spearmanr(f.attn, f.ic_drop_total).correlation
rho_grad = spearmanr(m.grad, m.ic_drop_total).correlation
rho_ag = spearmanr(f.attn, f.grad).correlation
print("spearman attn vs perm", rho_attn, "grad vs perm (MLP)", rho_grad, "attn vs grad", rho_ag, "n", len(f), len(m))

fig, ax = plt.subplots(1, 2, figsize=(122 * MM, 46 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1]))
a = ax[0]
t = m.head(12).iloc[::-1]
a.barh(np.arange(len(t)), t.ic_drop_total * 100, color=ORANGE, height=0.65)
a.set_yticks(np.arange(len(t)), t.feature, fontsize=6.2)
a.set_xlabel(r"IC drop when shuffled ($\times 10^{-2}$)")
a.set_title("(a) Permutation importance, small MLP", fontsize=7, loc="left")
a = ax[1]
a.scatter(f.attn * 100, f.ic_drop_total * 100, s=6, color=NAVY, alpha=0.6, lw=0)
for _, r in f.sort_values("attn", ascending=False).head(2).iterrows():
    a.annotate(r.feature, (r.attn * 100, r.ic_drop_total * 100), fontsize=5.6, color=GRAY, xytext=(-4, 5),
               textcoords="offset points", ha="right")
for _, r in f.sort_values("ic_drop_total", ascending=False).head(2).iterrows():
    a.annotate(r.feature, (r.attn * 100, r.ic_drop_total * 100), fontsize=5.6, color=ORANGE, xytext=(4, 0),
               textcoords="offset points", va="center")
a.axhline(0, color="black", lw=0.5)
a.text(0.97, 0.06, f"Spearman {rho_attn:.2f}", transform=a.transAxes, ha="right", va="bottom", fontsize=6.4, color=NAVY)
a.set_xlabel(r"Mean attention weight ($\times 10^{-2}$)")
a.set_ylabel(r"IC drop ($\times 10^{-2}$)")
a.set_title("(b) Attention against permutation", fontsize=7, loc="left")
save(fig, "fig_fimp")
