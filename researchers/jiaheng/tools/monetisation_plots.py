"""Monetisation and deep-only figures for alpha_research.ipynb, drawn inline in the house style.

The figure code follows scripts/plot_monetisation.py, scripts/horizon_ic.py and scripts/ls_grid.plot_grid, with
full-width (7.2 in) layouts and the Okabe-Ito palette of eqdl.plotting. Every function returns the figure and
leaves saving and showing to the caller.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

from eqdl.plotting.style import PALETTE

COST_COLORS = (("spread", "Half-spread", PALETTE["blue"]), ("fees", "Fees and borrow", PALETTE["orange"]),
               ("impact", "Impact", PALETTE["green"]))
AUM_LABELS = {1e6: "1M", 1e7: "10M", 5e7: "50M", 1e8: "100M", 1e9: "1B"}


def _err(d: pd.DataFrame, col: str) -> list:
    """Asymmetric error bars from the columns col, col_lo and col_hi."""
    return [d[col] - d[f"{col}_lo"], d[f"{col}_hi"] - d[col]]


def plot_horizon_ic(df: pd.DataFrame) -> plt.Figure:
    """Marginal and cumulative IC of the forecast against the holding horizon.

    Args:
        df: results/monetisation/horizon_ic.csv (columns signal, view, h, ic, se, p).

    Returns:
        The figure, two panels: (a) IC with the residual return of day t+1+k only, (b) IC with the residual return
        cumulated over days t+2 to t+1+h. Open black circles mark p < 0.05.
    """
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    style = {"Bagged MLP": (PALETTE["blue"], "o", "-"), "v0 baseline": (PALETTE["grey"], "s", "--")}
    for ax, view, title in ((axs[0], "marginal", "(a) Day $t+1+k$ only"),
                            (axs[1], "cumulative", "(b) Days $t+2$ to $t+1+h$")):
        for k, (name, (c, mk, ls)) in enumerate(style.items()):
            d = df[(df.signal == name) & (df.view == view)]
            x = d.h + (k - 0.5) * 0.25
            ax.errorbar(x, 100 * d.ic, yerr=196 * d.se, marker=mk, ls=ls, ms=2.5, lw=0.9, capsize=1.5, color=c,
                        label="Bagged MLP (adopted)" if k == 0 else "Baseline v0")
            s = d.p < 0.05
            ax.scatter(x[s], 100 * d.ic[s], s=16, facecolors="none", edgecolors=PALETTE["black"], lw=0.6, zorder=5)
        ax.axhline(0, color=PALETTE["black"], lw=0.6)
        ax.set_title(title)
    axs[0].set(xlabel="Day $k$ after the trade", ylabel=r"Mean daily rank IC ($\times 10^{-2}$)")
    axs[1].set(xlabel="Holding horizon $h$ (days)")
    axs[0].legend(loc="upper right")
    return fig


def plot_ls_grid(df: pd.DataFrame) -> plt.Figure:
    """Rolling rank books held as L daily tranches: gross Sharpe, cost decomposition and net Sharpe.

    Args:
        df: results/monetisation/ls_grid.csv (one row per number of tranches L and signal half-life hl).

    Returns:
        The figure with three panels against L.
    """
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.1))
    hls = sorted(df.hl.unique())
    colors = [PALETTE[c] for c in ("blue", "orange", "green", "red", "purple")]
    for k, hl in enumerate(hls):
        g = df[df.hl == hl].sort_values("L")
        x = np.arange(len(g)) + (k - (len(hls) - 1) / 2) * 0.08
        lab = "no smoothing" if hl == 0 else f"half-life {hl:g}"
        axs[0].errorbar(x, g.sharpe_gross, yerr=_err(g, "sharpe_gross"), fmt="o-", ms=2.5, lw=0.9, capsize=1.5,
                        color=colors[k], label=lab)
        axs[2].errorbar(x, g.sharpe_net, yerr=_err(g, "sharpe_net"), fmt="o-", ms=2.5, lw=0.9, capsize=1.5,
                        color=colors[k])
    g = df[df.hl == 0].sort_values("L")
    x = np.arange(len(g))
    bottom = np.zeros(len(g))
    for key, lab, c in COST_COLORS:
        axs[1].bar(x, 100 * g[f"ann_{key}"], 0.6, bottom=bottom, color=c, label=lab)
        bottom += 100 * g[f"ann_{key}"].to_numpy()
    axs[1].plot(x, 100 * g.ann_gross, "o-", color=PALETTE["black"], ms=2.5, lw=0.9, label="Gross return")
    for ax in axs:
        ax.set_xticks(x, g.L)
        ax.set_xlabel("Tranches $L$ (holding days)")
    axs[0].set(ylabel="Sharpe ratio", title="(a) Gross Sharpe")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(hls), fontsize=8)
    axs[1].set(ylabel="% per year", title="(b) Costs, no smoothing")
    axs[1].legend(fontsize=7, loc="upper right")
    axs[2].axhline(0, color=PALETTE["black"], lw=0.6)
    axs[2].set(ylabel="Sharpe ratio", title="(c) Net Sharpe")
    return fig


def plot_mapping(m: pd.DataFrame, h: pd.DataFrame) -> plt.Figure:
    """Net Sharpe and transfer coefficient of the forecast-to-alpha mappings and of two heuristic books.

    Args:
        m: results/monetisation/opt_mapping_ff5.csv (one row per mapping kind).
        h: results/monetisation/heuristic_books.csv (rank and decile books for several L).

    Returns:
        The figure: (a) net Sharpe with 95% intervals, (b) transfer coefficient of the optimised books.
    """
    names = {"z": "Linear $z$", "winsor": "Winsorised $z$", "sqrt": r"sign$(z)\sqrt{|z|}$", "rank": "Rank",
             "quantile": "Top/bottom 20%"}
    h = h[h.L == 5]
    lab = [names[k] for k in m.kind] + ["Rank book, $L=5$", "Decile book, $L=5$"]
    d = pd.concat([m[["sharpe_net", "sharpe_net_lo", "sharpe_net_hi"]],
                   h[["sharpe_net", "sharpe_net_lo", "sharpe_net_hi"]]], ignore_index=True)
    y = np.arange(len(lab))[::-1]
    col = [PALETTE["blue"]] * len(m) + [PALETTE["grey"]] * len(h)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for i in range(len(lab)):
        axs[0].errorbar(d.sharpe_net[i], y[i], xerr=[[d.sharpe_net[i] - d.sharpe_net_lo[i]],
                                                     [d.sharpe_net_hi[i] - d.sharpe_net[i]]],
                        fmt="o", color=col[i], ms=3.5, capsize=1.5, lw=0.9)
    axs[0].set_yticks(y, lab)
    axs[0].axvline(0, color=PALETTE["black"], lw=0.6)
    axs[0].grid(axis="y", visible=False)
    axs[0].set(xlabel="Net Sharpe ratio, 95% interval", title="(a) Optimised (blue) and heuristic (grey) books")
    axs[1].barh(y[:len(m)], m.tc, color=PALETTE["blue"], height=0.6)
    axs[1].set_yticks(y[:len(m)], [names[k] for k in m.kind])
    axs[1].grid(axis="y", visible=False)
    axs[1].set(xlabel="Transfer coefficient", title="(b) Transfer coefficient")
    return fig


def plot_books(daily: Path, cap: pd.DataFrame) -> plt.Figure:
    """Long-short book of the adopted signal against the baseline, its costs across AUM, and its capacity.

    Args:
        daily: results/monetisation/daily, which holds the daily gross and net returns of the compared books.
        cap: results/monetisation/opt_capacity_ff5.csv (one row per AUM and impact coefficient Y).

    Returns:
        The figure: (a) growth of one dollar, net and gross, (b) gross return and cost decomposition at Y = 1,
        (c) net Sharpe against AUM for Y = 0.5, 1 and 1.5.
    """
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    for s, lab, c, ls in (("bag", "Bagged MLP", PALETTE["blue"], "-"), ("v0", "Baseline v0", PALETTE["grey"], "--")):
        d = pd.read_parquet(daily / f"opt_compare_ff5_hl0_kappa2.0_neutralff5_signal{s}_long_onlyFalse.parquet")
        axs[0].plot(d.index, (1 + d.net).cumprod(), color=c, ls=ls, lw=1.1, label=f"{lab}, net")
        axs[0].plot(d.index, (1 + d.gross).cumprod(), color=c, ls=ls, lw=0.6, alpha=0.5, label=f"{lab}, gross")
    axs[0].set_yscale("log")
    axs[0].yaxis.set_major_locator(FixedLocator([0.8, 1, 1.25, 1.5, 2, 2.5]))
    axs[0].yaxis.set_minor_locator(NullLocator())
    axs[0].yaxis.set_major_formatter(ScalarFormatter())
    axs[0].xaxis.set_major_locator(mdates.YearLocator(3))
    axs[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axs[0].set(ylabel=r"Growth of \$1 (log scale)", title=r"(a) Long-short book, \$10M")
    axs[0].legend(fontsize=7, loc="upper left")
    c = cap[cap.y_imp == 1.0].sort_values("aum")
    x = np.arange(len(c))
    bottom = np.zeros(len(c))
    for key, lab, col in COST_COLORS:
        axs[1].bar(x, 100 * c[f"ann_{key}"], 0.6, bottom=bottom, color=col, label=lab)
        bottom += 100 * c[f"ann_{key}"].to_numpy()
    axs[1].plot(x, 100 * c.ann_gross, "o-", color=PALETTE["black"], ms=2.5, lw=0.9, label="Gross return")
    axs[1].set(ylabel="% per year", title="(b) Gross return and costs")
    axs[1].legend(fontsize=7, loc="upper right")
    for j, (yi, ls, col) in enumerate(((0.5, ":", PALETTE["sky"]), (1.0, "-", PALETTE["blue"]),
                                       (1.5, "--", PALETTE["purple"]))):
        g = cap[cap.y_imp == yi].sort_values("aum")
        axs[2].errorbar(np.arange(len(g)) + (j - 1) * 0.1, g.sharpe_net, yerr=_err(g, "sharpe_net"), fmt="o",
                        ls=ls, ms=2.5, lw=0.9, capsize=1.5, color=col, label=f"$Y = {yi:g}$")
    axs[2].axhline(0, color=PALETTE["black"], lw=0.6)
    axs[2].set(ylabel="Net Sharpe ratio", title="(c) Capacity")
    axs[2].legend(fontsize=7, loc="upper right")
    for ax in axs[1:]:
        ax.set_xticks(x, [AUM_LABELS.get(a, f"{a:g}") for a in c.aum])
        ax.set_xlabel(r"AUM (\$)")
        ax.grid(axis="x", visible=False)
    return fig


def plot_feature_importance(fi: pd.DataFrame, fam: pd.DataFrame, model: str = "MLP (small)",
                            other: str = "MLP-1024", top: int = 15) -> plt.Figure:
    """Permutation importance of the factors and of the factor families, with gradient saliency for comparison.

    Args:
        fi: results/diagnostics/feature_importance.csv (columns model, feature, ic_drop, ic_drop_total, grad).
        fam: results/diagnostics/feature_importance_family.csv (columns model, family, ic_drop_total).
        model: Model that orders the factors and families and whose saliency is compared in panel (c).
        other: Second model shown next to it in panel (a).
        top: Number of factors and families shown.

    Returns:
        The figure: (a) the factors with the largest permutation IC drop over all test days, for both models,
        (b) the families of the first model, (c) the IC drop in the years the factor is used against gradient
        saliency, as ranks over all factors of the first model.
    """
    d = fi[fi.model == model]
    t = d.nlargest(top, "ic_drop_total")[::-1]
    o = fi[fi.model == other].set_index("feature").ic_drop_total.reindex(t.feature).fillna(0)
    f = fam[fam.model == model].nlargest(top, "ic_drop_total")[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    y = np.arange(len(t))
    axs[0].barh(y + 0.2, 100 * t.ic_drop_total, 0.4, color=PALETTE["blue"], label="MLP, width 32")
    axs[0].barh(y - 0.2, 100 * o.to_numpy(), 0.4, color=PALETTE["orange"], label="MLP, width 1024")
    axs[0].set_yticks(y, t.feature)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=8)
    axs[0].set(xlabel=r"IC drop ($\times 10^{-2}$)", title="(a) Factors")
    axs[1].barh(f.family, 100 * f.ic_drop_total, color=PALETTE["blue"], height=0.65)
    axs[1].set(xlabel=r"IC drop ($\times 10^{-2}$)", title="(b) Families")
    for ax in axs[:2]:
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    axs[2].scatter(d.grad.rank(pct=True), d.ic_drop.rank(pct=True), s=6, color=PALETTE["blue"], alpha=0.6, lw=0)
    rho = d[["ic_drop", "grad"]].corr("spearman").iloc[0, 1]
    axs[2].set(xlabel="Gradient saliency (rank)", ylabel="Permutation IC drop (rank)",
               xticks=[0, 0.5, 1], yticks=[0, 0.5, 1],
               title=f"(c) Agreement, Spearman {rho:.2f}", xlim=(0, 1), ylim=(0, 1))
    return fig
