"""Multiple-testing control: Holm and the Romano and Wolf (2005) bootstrap stepdown."""
from typing import Dict, Union

import numpy as np
import pandas as pd

from eqdl.stats.block_length import select_block_length
from eqdl.stats.replicates import bootstrap_replicates
from eqdl.stats.statistics import StatFn, resolve_statistic
from eqdl.stats.hypothesis import ALTERNATIVES, bootstrap_p_value


def holm(p_values: Union[pd.Series, np.ndarray]) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (family-wise error control, any dependence)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    adj[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return adj


def romano_wolf_test(candidates: Dict[str, pd.Series], baseline: pd.Series, statistic: Union[str, StatFn] = "mean",
                     alternative: str = "greater", block_length: Union[int, str, None] = "auto",
                     n_boot: int = 10000, seed: int = 0, alpha: float = 0.05,
                     periods_per_year: float = 52) -> pd.DataFrame:
    """Compare several candidates with one baseline and control the family-wise error rate.

    All series are resampled jointly with the same paths, so the stepdown uses the actual dependence between the
    candidates. Romano and Wolf is less conservative than Holm when the candidates are correlated, which is the
    usual case for variants of one model.

    Args:
        candidates: Name to series of each candidate (weekly IC, or daily excess returns).
        baseline: Series of the reference.
        statistic: 'mean', 'sharpe' or a statistic function.
        alternative: 'greater' (default, adoption tests), 'less' or 'two-sided'.
        block_length: Mean block length, or 'auto' (largest choice over the pairwise differences).
        n_boot: Number of resamples.
        seed: Random seed.
        alpha: Level of the confidence intervals.
        periods_per_year: Annualisation of the Sharpe ratio.

    Returns:
        One row per candidate: difference, bootstrap se, percentile CI, raw p-value, Holm and Romano-Wolf adjusted
        p-values.
    """
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")
    stat = resolve_statistic(statistic, periods_per_year)
    names = list(candidates)
    frame = pd.concat([candidates[n] for n in names] + [baseline], axis=1).dropna()
    data = frame.to_numpy(dtype=float)

    def theta_fn(x):
        s = stat(x)
        return s[..., :-1] - s[..., -1:]

    if block_length in (None, "auto"):
        def pair_fn(x):
            s = stat(x)
            return (s[..., 0] - s[..., 1])[..., None]

        block_length = max(select_block_length(data[:, [j, -1]], pair_fn, squares=statistic == "sharpe",
                                               seed=seed).chosen for j in range(len(names)))
    est = theta_fn(data[None])[0]
    reps = bootstrap_replicates(data, theta_fn, block_length, n_boot, seed)
    se = reps.std(axis=0, ddof=1)
    t_obs = est / se
    t_null = (reps - est) / se
    if alternative == "two-sided":
        t_obs, t_null = np.abs(t_obs), np.abs(t_null)
    elif alternative == "less":
        t_obs, t_null = -t_obs, -t_null
    order = np.argsort(-t_obs)
    p_rw = np.empty(len(names))
    running = 0.0
    for step, j in enumerate(order):
        remaining = order[step:]
        p = (1 + (t_null[:, remaining].max(axis=1) >= t_obs[j]).sum()) / (1 + n_boot)
        running = max(running, p)
        p_rw[j] = running
    p_raw = np.array([bootstrap_p_value(est[j], reps[:, j], 0.0, alternative) for j in range(len(names))])
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2], axis=0)
    return pd.DataFrame({"difference": est, "se": se, "ci_low": lo, "ci_high": hi, "p_raw": p_raw,
                         "p_holm": holm(p_raw), "p_romano_wolf": p_rw, "block": block_length,
                         "n_obs": len(frame)}, index=names)
