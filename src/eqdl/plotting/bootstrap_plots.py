"""Figures that document a block-bootstrap test: the sampling and null distributions, and the block-length scan."""
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sps

from eqdl.plotting.style import PALETTE
from eqdl.stats.block_length import BlockLengthResult
from eqdl.stats.hypothesis import BootstrapResult

_ALT_TEXT = {"two-sided": r"$H_1\colon \theta \neq %s$", "greater": r"$H_1\colon \theta > %s$",
             "less": r"$H_1\colon \theta < %s$"}


def _g(v: float) -> str:
    """Three significant digits, plain notation."""
    return f"{v:.3g}"


def _fmt_p(p: float) -> str:
    return r"$p < 0.001$" if p < 1e-3 else rf"$p = {p:.3f}$"


def _hist_with_normal(ax, values: np.ndarray, centre: float, se: float, color: str, bins: int = 80):
    ax.hist(values, bins=bins, density=True, color=color, alpha=0.35, edgecolor="none")
    grid = np.linspace(values.min(), values.max(), 400)
    ax.plot(grid, sps.norm.pdf(grid, centre, se), color=color, lw=1.4)
    return grid


def plot_bootstrap_test(res: BootstrapResult, quantity: str, units: str = "", scale: float = 1.0,
                        title: Optional[str] = None, figsize: Tuple[float, float] = (8.0, 3.0)) -> plt.Figure:
    """Two-panel figure of a bootstrap test.

    Left panel: bootstrap distribution of the estimate with its normal fit, the percentile confidence interval and
    the null value, i.e. how far the estimate is from zero. Right panel: the distribution under the null (recentred
    at the null value), the observed estimate and the shaded rejection area whose mass is the p-value.

    Args:
        res: Result of ``bootstrap_test`` or ``paired_bootstrap_test``.
        quantity: Plain-language name of the statistic, used on the x axis (e.g. "Mean weekly rank IC").
        units: Units appended to the x label (e.g. "%").
        scale: Multiplier applied to all values for display (e.g. 100 for percent).
        title: Figure title, default built from ``res.label``.
        figsize: Figure size in inches.

    Returns:
        The figure.
    """
    est, se, null = res.estimate * scale, res.se * scale, res.null_value * scale
    reps = res.replicates * scale
    lo, hi = res.ci[0] * scale, res.ci[1] * scale
    xlabel = f"{quantity} ({units})" if units else quantity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=False)

    _hist_with_normal(ax1, reps, est, se, PALETTE["blue"])
    ax1.axvspan(lo, hi, color=PALETTE["blue"], alpha=0.08, lw=0)
    ax1.axvline(est, color=PALETTE["blue"], lw=1.4, label=rf"estimate $\hat\theta$ = {_g(est)}")
    ax1.axvline(null, color=PALETTE["black"], lw=1.0, ls="--", label=rf"null value $\theta_0$ = {_g(null)}")
    ax1.plot([], [], color=PALETTE["blue"], alpha=0.25, lw=6,
             label=f"{100 * (1 - res.alpha):.0f}% CI [{_g(lo)}, {_g(hi)}]")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Density")
    ax1.set_title(r"(a) Bootstrap distribution of $\hat\theta$")
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.45)
    ax1.legend(loc="upper left", fontsize=8)

    null_reps = reps - est + null
    _hist_with_normal(ax2, null_reps, null, se, PALETTE["grey"])
    if res.alternative in ("two-sided", "greater"):
        edge = abs(est - null) if res.alternative == "two-sided" else est - null
        ax2.axvspan(null + edge, max(null_reps.max(), null + edge), color=PALETTE["red"], alpha=0.25, lw=0)
    if res.alternative in ("two-sided", "less"):
        edge = abs(est - null) if res.alternative == "two-sided" else null - est
        ax2.axvspan(min(null_reps.min(), null - edge), null - edge, color=PALETTE["red"], alpha=0.25, lw=0)
    ax2.axvline(est, color=PALETTE["blue"], lw=1.4)
    ax2.axvline(null, color=PALETTE["black"], lw=1.0, ls="--")
    ax2.set_xlim(min(null_reps.min(), est) - 0.5 * se, max(null_reps.max(), est) + 0.5 * se)
    alt = _ALT_TEXT[res.alternative] % _g(null)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.45)
    ax2.text(0.98, 0.95, f"{alt}\nbootstrap {_fmt_p(res.p_value)}\nnormal approx. {_fmt_p(res.p_normal)}\n"
             f"mean block {res.block_length}, $n$ = {res.n_obs}", transform=ax2.transAxes, ha="right", va="top",
             fontsize=8, linespacing=1.4)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Density")
    ax2.set_title(r"(b) Null distribution and observed $\hat\theta$")
    fig.suptitle(title or res.label)
    return fig


def plot_block_length(block: BlockLengthResult, quantity: str, unit_name: str = "observations",
                      scale: float = 1.0, title: Optional[str] = None,
                      figsize: Tuple[float, float] = (4.6, 3.0)) -> plt.Figure:
    """Bootstrap standard error against the mean block length, with the plateau and the chosen length.

    Args:
        block: Result of ``select_block_length`` (attached to a ``BootstrapResult`` as ``res.block``).
        quantity: Name of the statistic whose standard error is shown.
        unit_name: Time unit of one observation, e.g. "trading days" or "weeks".
        scale: Multiplier applied to the standard error for display.
        title: Figure title.
        figsize: Figure size in inches.

    Returns:
        The figure.
    """
    se = block.se * scale
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(block.grid, se, marker="o", ms=3.5, color=PALETTE["blue"], label="stationary bootstrap (simulated)")
    if block.theory is not None:
        ax.plot(block.grid, block.theory["stationary_kernel"] * scale, color=PALETTE["purple"], lw=1.2, ls="-.",
                label="stationary bootstrap (analytical kernel)")
        ax.plot(block.grid, block.theory["newey_west"] * scale, color=PALETTE["black"], lw=1.2, ls="--",
                label="Newey-West, lag = block length")
    if block.found_plateau:
        lvl = block.plateau_se * scale
        ax.fill_between([block.plateau_start, block.plateau_end], lvl * (1 - block.tol), lvl * (1 + block.tol),
                        color=PALETTE["green"], alpha=0.15, lw=0,
                        label=rf"plateau: blocks {block.plateau_start} to {block.plateau_end}, SE within $\pm${100 * block.tol:.0f}%")
        ax.axhline(lvl, color=PALETTE["green"], lw=0.8, ls=":")
    ax.axvline(block.politis_white, color=PALETTE["orange"], lw=1.0, ls=":",
               label=f"Politis-White estimate = {block.politis_white:.1f}")
    ax.axvline(block.chosen, color=PALETTE["red"], lw=1.4, label=f"chosen block length = {block.chosen}")
    top = se.max() if block.theory is None else max(se.max(), block.theory.to_numpy().max() * scale)
    ax.set_ylim(0, top * 1.75)
    ax.set_xscale("log")
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if t <= block.grid.max() * 1.2]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(f"Mean block length or Newey-West lag ({unit_name}, log scale)")
    ax.set_ylabel(f"Standard error of {quantity}")
    ax.set_title(title or "Choice of the bootstrap block length")
    ax.legend(fontsize=8, loc="upper left")
    return fig
