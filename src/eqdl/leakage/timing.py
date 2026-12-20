"""Statistical look-ahead diagnostics that work on any signal (a raw feature, a model score, a portfolio weight).

``ic_term_structure``: rank IC of the signal formed at t with the single-day residual return of day t + k, for k
from negative (past days) to positive (future days). A legitimate signal can be strongly related to past days and
decays smoothly into the future. A spike on one future day, especially k = 1 (the day between signal and trade) or
a day inside the label window, is the fingerprint of a leak.

``delay_profile``: rank IC with the main label when the signal is made artificially stale by d extra days. The
first-step test asks whether losing the first day costs significantly more IC than losing each following day. A
genuine fast signal shows a moderate first-step loss, a leak shows a cliff.
"""
from typing import Iterable

import numpy as np
import pandas as pd

from eqdl.evaluation.ic import daily_rank_ic
from eqdl.stats.hypothesis import BootstrapResult, bootstrap_test


def ic_term_structure(signal: pd.DataFrame, daily_resid: pd.DataFrame, universe: pd.DataFrame,
                      offsets: Iterable[int] = range(-5, 11)) -> pd.DataFrame:
    """Mean daily rank IC of the signal at t with the residual return of day t + k.

    Args:
        signal: Dates x tickers, formed at the close of each day.
        daily_resid: Realised daily residual returns (``eqdl.data.realized_residual``).
        universe: Membership on the signal date.
        offsets: Day offsets k.

    Returns:
        One row per offset with the mean IC, its bootstrap standard error and the number of days.
    """
    rows = []
    for k in offsets:
        ic = daily_rank_ic(signal, daily_resid.shift(-k), universe).dropna()
        res = bootstrap_test(ic, block_length="auto", n_boot=2000, label=f"k={k}")
        rows.append({"offset": k, "mean_ic": ic.mean(), "se": res.se, "p_value": res.p_value, "days": len(ic)})
    return pd.DataFrame(rows).set_index("offset")


def delay_profile(signal: pd.DataFrame, label: pd.DataFrame, universe: pd.DataFrame,
                  delays: Iterable[int] = range(0, 6)) -> pd.DataFrame:
    """Daily rank IC with the main label when the signal is delayed by d extra trading days.

    Args:
        signal: Dates x tickers, formed at the close of each day.
        label: Main forward label aligned to the decision date (``DailyDataset.label_resid``).
        universe: Membership on the decision date.
        delays: Extra delays d; the signal of day t - d is used for the decision of day t.

    Returns:
        Dates x delays frame of daily ICs (columns are the delays).
    """
    return pd.DataFrame({d: daily_rank_ic(signal.shift(d), label, universe) for d in delays})


def first_step_test(profile: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> BootstrapResult:
    """Is the IC lost by the first day of delay larger than the average loss of the following days?

    The statistic is the mean over days of ``(IC_0 - IC_1) - mean_{d>=1}(IC_d - IC_{d+1})``, tested one-sided
    (greater) with the block bootstrap. A large positive value is a cliff after day 0.

    Args:
        profile: Output of ``delay_profile`` with delays 0, 1, 2, ...

    Returns:
        A ``BootstrapResult``.
    """
    p = profile.dropna()
    later = -p.diff(axis=1).iloc[:, 2:].mean(axis=1)
    excess = (p[0] - p[1]) - later
    return bootstrap_test(excess, alternative="greater", n_boot=n_boot, seed=seed,
                          label="Extra IC lost by the first day of delay")
