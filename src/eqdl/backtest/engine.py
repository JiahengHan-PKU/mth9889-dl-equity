"""Daily accounting of a book made of staggered tranches.

Timeline. A target decided at the close of day t is traded at the close of day t + lag. Positions then earn the
returns of the following days. Every day, each tranche's holdings drift with prices and its cash earns the
risk-free rate. A tranche is traded only at its own rebalance dates, so with K tranches rebalanced on consecutive
days the book is K overlapping portfolios, each held K days. One tranche rebalanced on weekly anchors reproduces the
baseline's weekly book.

Costs are ``cost_bps`` per unit of traded value. Turnover is measured, in the fixed mode, as the sum of absolute
differences between the new target and the tranche's drifted holdings, over the union of old and new names. The
baseline mode reproduces cell 29: difference between consecutive target weights on the new names only.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Trade:
    """One rebalance instruction: tranche id, target weights and the optimiser status."""
    tranche: int
    weights: pd.Series
    status: str = "ok"


@dataclass
class BookResult:
    """Daily returns and NAV of the book, and one log row per executed trade."""
    returns: pd.Series
    nav: pd.Series
    trades: pd.DataFrame = field(repr=False)

    @property
    def avg_turnover(self) -> float:
        """Mean turnover per rebalance (sum of absolute weight changes of the traded tranche)."""
        return float(self.trades["turnover"].mean()) if len(self.trades) else 0.0


def run_book(daily_returns: pd.DataFrame, rf: pd.Series, decisions: Dict[int, Trade], lag: int, n_tranches: int,
             start: int, end: int, cost_bps: float = 10.0, turnover_mode: str = "drifted",
             cash_earns_rf: bool = True) -> BookResult:
    """Run the book from position ``start`` to ``end`` (inclusive) of the daily calendar.

    Args:
        daily_returns: Daily returns of every ticker (NaN counts as zero, the position is frozen).
        rf: Daily risk-free rate.
        decisions: Decision position (close of day t) to ``Trade``.
        lag: Trading days between decision and execution.
        n_tranches: Number of tranches K. Each starts as 1/K of the capital, in cash.
        start: First accounting position; returns are booked from start + 1.
        end: Last accounting position.
        cost_bps: Cost per unit of traded value, basis points.
        turnover_mode: 'drifted' (fixed) or 'baseline' (cell 29 behaviour).
        cash_earns_rf: Cash accrues the daily risk-free rate (False reproduces the baseline's zero-return weeks).

    Returns:
        A ``BookResult`` with daily returns indexed from start + 1 to end.
    """
    R = np.nan_to_num(daily_returns.to_numpy(dtype=float), nan=0.0)
    rfv = rf.reindex(daily_returns.index).fillna(0.0).to_numpy()
    col = {c: i for i, c in enumerate(daily_returns.columns)}
    N = R.shape[1]
    H = np.zeros((n_tranches, N))
    cash = np.full(n_tranches, 1.0 / n_tranches)
    prev_target: List[pd.Series] = [pd.Series(dtype=float) for _ in range(n_tranches)]
    execute = {}
    for t, trade in decisions.items():
        execute.setdefault(t + lag, []).append((t, trade))
    nav, log = [], []
    for d in range(start, end + 1):
        if d > start:
            H *= 1.0 + R[d]
            if cash_earns_rf:
                cash *= 1.0 + rfv[d]
        for t, trade in execute.get(d, []):
            k = trade.tranche
            value = H[k].sum() + cash[k]
            w = trade.weights
            target = np.zeros(N)
            if len(w):
                target[[col[a] for a in w.index]] = w.to_numpy()
            if turnover_mode == "baseline":
                if len(w) == 0:
                    turnover = 0.0
                elif prev_target[k].empty:
                    turnover = float(w.abs().sum())
                else:
                    turnover = float((w - prev_target[k].reindex(w.index, fill_value=0.0)).abs().sum())
                if len(w):
                    prev_target[k] = w
            else:
                current = H[k] / value if value > 0 else np.zeros(N)
                turnover = float(np.abs(target - current).sum())
            cost = cost_bps / 1e4 * turnover * value
            value -= cost
            H[k] = target * value
            cash[k] = value - H[k].sum()
            log.append({"decision": daily_returns.index[t], "executed": daily_returns.index[d], "tranche": k,
                        "turnover": turnover, "cost": cost / (value + cost), "names": int(len(w)),
                        "status": trade.status})
        nav.append(H.sum() + cash.sum())
    idx = daily_returns.index[start:end + 1]
    nav = pd.Series(nav, idx, name="nav")
    return BookResult(nav.pct_change().iloc[1:], nav, pd.DataFrame(log))
