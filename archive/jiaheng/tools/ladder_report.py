"""Tables, paired tests and figures of the bug-fix ladder, read from ``results/ladder/<period>``."""
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from eqdl.paths import JIAHENG_DIR
from eqdl.plotting.style import PALETTE
from eqdl.stats import bootstrap_test, paired_bootstrap_test

LADDER_DIR = JIAHENG_DIR / "results" / "ladder"
OBJ_LABEL = {"max_sharpe": "Max Sharpe", "target_risk": "Target risk", "target_return": "Target return"}
OBJ_COLOR = {"max_sharpe": PALETTE["blue"], "target_risk": PALETTE["orange"], "target_return": PALETTE["green"]}


def load_ladder(period: str = "dev") -> Dict[int, dict]:
    """Per-rung results saved by ``scripts/run_ladder.py``, keyed by rung number."""
    out = {}
    for p in sorted((LADDER_DIR / period).glob("R*.pkl"), key=lambda p: int(p.stem[1:])):
        out[int(p.stem[1:])] = pickle.load(open(p, "rb"))
    return out


def excess(res: dict, objective: str, rf: pd.Series) -> pd.Series:
    r = res["returns"][objective]
    return r - rf.reindex(r.index).fillna(0.0)


def rung_stats(lad: Dict[int, dict], rf: pd.Series, n_boot: int = 10000) -> pd.DataFrame:
    """Mean IC and net Sharpe of every rung and objective, each with a block-bootstrap 95% CI (two-sided)."""
    rows = []
    for k, res in lad.items():
        ic = bootstrap_test(res["ic"].dropna(), "mean", n_boot=n_boot)
        for o in res["returns"]:
            sh = bootstrap_test(excess(res, o, rf), "sharpe", periods_per_year=252, n_boot=n_boot)
            rows.append({"rung": k, "name": res["rung"]["name"], "objective": o, "ic": ic.estimate,
                         "ic_lo": ic.ci[0], "ic_hi": ic.ci[1], "ic_p": ic.p_value, "sharpe": sh.estimate,
                         "sharpe_lo": sh.ci[0], "sharpe_hi": sh.ci[1], "sharpe_p": sh.p_value})
    return pd.DataFrame(rows)


def step_tests(lad: Dict[int, dict], rf: pd.Series, n_boot: int = 10000) -> pd.DataFrame:
    """Paired two-sided tests of rung k against rung k - 1: mean IC on common dates, Sharpe on common days."""
    rows = []
    keys = sorted(lad)
    for prev, k in zip(keys[:-1], keys[1:]):
        a, b = lad[k], lad[prev]
        t = paired_bootstrap_test(a["ic"], b["ic"], "mean", n_boot=n_boot, label="IC")
        rows.append({"rung": k, "name": a["rung"]["name"], "metric": "mean IC", "objective": "",
                     **t.as_row().drop("alternative").to_dict()})
        for o in a["returns"]:
            t = paired_bootstrap_test(excess(a, o, rf), excess(b, o, rf), "sharpe", periods_per_year=252,
                                      n_boot=n_boot)
            rows.append({"rung": k, "name": a["rung"]["name"], "metric": "Sharpe", "objective": o,
                         **t.as_row().drop("alternative").to_dict()})
    return pd.DataFrame(rows)


def plot_ladder(stats: pd.DataFrame, figsize=(7.0, 4.6)) -> plt.Figure:
    """(a) Mean rank IC per rung, (b) net Sharpe per rung and objective, both with 95% bootstrap CIs."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    ic = stats.drop_duplicates("rung").sort_values("rung")
    x = ic["rung"].to_numpy()
    ax1.bar(x, ic["ic"], color=PALETTE["grey"], width=0.6)
    ax1.errorbar(x, ic["ic"], yerr=[ic["ic"] - ic["ic_lo"], ic["ic_hi"] - ic["ic"]], fmt="none", ecolor="k",
                 capsize=2, lw=0.8)
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_ylabel("Mean rank IC")
    ax1.set_title("(a) Forecast skill: rank IC with the 5-day forward FF5 residual")
    w = 0.26
    for j, o in enumerate(OBJ_LABEL):
        s = stats[stats["objective"] == o].sort_values("rung")
        xs = s["rung"].to_numpy() + (j - 1) * w
        ax2.bar(xs, s["sharpe"], width=w, color=OBJ_COLOR[o], label=OBJ_LABEL[o])
        ax2.errorbar(xs, s["sharpe"], yerr=[s["sharpe"] - s["sharpe_lo"], s["sharpe_hi"] - s["sharpe"]],
                     fmt="none", ecolor="k", capsize=1.5, lw=0.7)
    ax2.axhline(0, color="k", lw=0.6)
    ax2.set_ylabel("Net Sharpe ratio (annualised)")
    ax2.set_title("(b) Net performance after 10 bps costs")
    ax2.set_xticks(x, [f"R{k}" for k in x])
    ax2.set_xlabel("Ladder rung (each rung fixes one more defect of the baseline)")
    ax2.set_ylim(top=max(1.6, float(stats["sharpe_hi"].max()) + 0.45))
    ax2.legend(ncol=3, loc="upper center")
    return fig


def plot_equity(lad: Dict[int, dict], rungs: List[int], objective: str, market: pd.Series,
                figsize=(7.0, 3.2)) -> plt.Figure:
    """Cumulative net return of selected rungs for one objective, with the market on the same days."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = [PALETTE["grey"], PALETTE["orange"], PALETTE["blue"], PALETTE["green"], PALETTE["red"]]
    for c, k in zip(colors, rungs):
        r = lad[k]["returns"][objective]
        ax.plot((1 + r).cumprod(), color=c, label=lad[k]["rung"]["name"])
    m = market.reindex(r.index).fillna(0.0)
    ax.plot((1 + m).cumprod(), color="k", lw=1.0, ls="--", label="Market (Mkt-RF + RF)")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.6, 0.8, 1, 1.5, 2, 3, 4, 6, 8]))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_xlabel("Date")
    ax.set_title(f"Cumulative net return, {OBJ_LABEL[objective]} objective")
    ax.legend(loc="upper left", ncol=2)
    return fig
