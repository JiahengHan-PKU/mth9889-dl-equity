"""Training window length for four models on S2, development period 2006 to 2015 (single seed, yearly refit): mean
daily rank IC with 95% stationary block bootstrap intervals for windows of 3, 5 and 8 years and an expanding window.
One-sided paired p-values (8 years better than 5, expanding better than 8) are saved to results/dl/window_table.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from deckstyle import GRAY, MM, NAVY, ORANGE, save
from eqdl.stats.block_length import politis_white_block_length
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.paths import JIAHENG_DIR

D = JIAHENG_DIR / "results" / "dl"
WINDOWS = ["3 years", "5 years", "8 years", "Expanding"]
MODELS = {  # label: (files for the four windows, colour, marker)
    "MLP": (["W_mlp_S2_w3", "A_mlp_S2", "W_mlp_S2_w8", "W_mlp_S2_w50"], ORANGE, "o"),
    "Ridge": (["bench_ridge_S2_w3", "bench_ridge_S2", "bench_ridge_S2_w8", "bench_ridge_S2_w50"], GRAY, "s"),
    "GRU": (["W_gru_S2_w3", "A_gru_S2", "W_gru_S2_w8", "W_gru_S2_w50"], NAVY, "^"),
    "CNN-Transformer": (["W_cnn_tf_S2_w3", "A_cnn_tf_S2", "W_cnn_tf_S2_w8", "W_cnn_tf_S2_w50"], NAVY, "D"),
}


def load(f):
    s = pd.read_parquet(D / f"ic_{f}.parquet")
    s = s["ic"] if "ic" in s else s.iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s.loc["2006-01-01":"2015-12-31"].dropna()


def boot_means(x, seed):
    b = politis_white_block_length(x[:, None])
    return x[stationary_bootstrap_indices(len(x), b, 10000, np.random.default_rng(seed))].mean(1)


def p_better(a, b):
    d = (a - b).dropna().to_numpy()
    r = boot_means(d, 1) - d.mean()
    return (1 + (r >= d.mean()).sum()) / (1 + len(r))


rows = []
for lab, (files, _, _) in MODELS.items():
    s = [load(f) for f in files]
    for w, x in zip(WINDOWS, s):
        lo, hi = np.quantile(boot_means(x.to_numpy(), 0), [0.025, 0.975])
        rows.append(dict(model=lab, window=w, ic=x.mean(), lo=lo, hi=hi))
    rows[-2]["p_vs_previous"] = p_better(s[2], s[1])
    rows[-1]["p_vs_previous"] = p_better(s[3], s[2])
tab = pd.DataFrame(rows)
tab.to_csv(D / "window_table.csv", index=False)
print(tab.round(4).to_string())

fig, ax = plt.subplots(figsize=(80 * MM, 50 * MM), layout="constrained")
off = dict(zip(MODELS, [-0.18, -0.06, 0.06, 0.18]))
for lab, (_, col, mk) in MODELS.items():
    t = tab[tab.model == lab]
    x = np.arange(4) + off[lab]
    ax.plot(x, t.ic * 100, color=col, lw=0.9, alpha=0.8)
    ax.errorbar(x, t.ic * 100, yerr=[(t.ic - t.lo) * 100, (t.hi - t.ic) * 100], fmt=mk, ms=3.2, color=col,
                mfc=col if lab in ("MLP", "Ridge", "GRU") else "white", elinewidth=0.9, capsize=1.5, label=lab)
ax.set_xticks(range(4), WINDOWS)
ax.set_ylabel(r"Mean daily rank IC ($\times 10^{-2}$)")
ax.set_xlabel("Training window")
ax.set_ylim(0, 4.6)
ax.legend(frameon=False, fontsize=6.3, ncol=2, loc="upper left")
save(fig, "fig_window")
