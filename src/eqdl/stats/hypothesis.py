"""One-sample and paired block-bootstrap tests.

Sidedness rule of the project, fixed before any experiment:

* An A/B adoption test (new component versus the current one) is one-sided, ``alternative='greater'``: the change
  is adopted only if it improves the metric, and the direction is stated before the run.
* Every other test is two-sided: whether an IC or a return differs from zero, sanity checks, and comparisons with
  no pre-stated direction.

The p-value imposes the null by recentring the bootstrap distribution at the null value (Hall and Wilson, 1991):
under H0, ``theta* - theta_hat + theta_0`` mimics the sampling distribution of ``theta_hat``.
"""
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy import stats as sps

from eqdl.stats.block_length import BlockLengthResult, select_block_length
from eqdl.stats.replicates import bootstrap_replicates
from eqdl.stats.statistics import StatFn, resolve_statistic
from eqdl.stats.theory import theoretical_se_curve

ALTERNATIVES = ("two-sided", "greater", "less")
ArrayLike = Union[pd.Series, np.ndarray]


@dataclass
class BootstrapResult:
    """Result of a bootstrap test of H0: theta = null_value.

    Attributes:
        label: Name of the quantity, used in tables and plots.
        statistic: Name of the statistic ('mean', 'sharpe' or the callable's name).
        estimate: theta_hat on the original sample (for paired tests, statistic(a) - statistic(b)).
        se: Bootstrap standard error.
        ci: Two-sided percentile confidence interval at level ``1 - alpha``.
        p_value: Bootstrap p-value under the recentred null.
        p_normal: p-value of the normal approximation ``(theta_hat - null) / se``.
        alternative: 'two-sided', 'greater' or 'less'.
        null_value: theta_0.
        block_length: Mean block length used.
        n_obs: Number of aligned observations.
        n_boot: Number of resamples.
        alpha: Level of the confidence interval.
        replicates: Bootstrap replicates theta*, shape ``(n_boot,)``.
        block: Block-length diagnostics, if the length was chosen automatically.
    """
    label: str
    statistic: str
    estimate: float
    se: float
    ci: tuple
    p_value: float
    p_normal: float
    alternative: str
    null_value: float
    block_length: int
    n_obs: int
    n_boot: int
    alpha: float
    replicates: np.ndarray = field(repr=False)
    block: Optional[BlockLengthResult] = field(default=None, repr=False)

    def as_row(self) -> pd.Series:
        """One table row: estimate, standard error, CI, p-values and the bootstrap settings."""
        return pd.Series({"estimate": self.estimate, "se": self.se, "ci_low": self.ci[0], "ci_high": self.ci[1],
                          "p_value": self.p_value, "p_normal": self.p_normal, "alternative": self.alternative,
                          "block": self.block_length, "n_obs": self.n_obs, "n_boot": self.n_boot}, name=self.label)


def bootstrap_p_value(estimate: float, replicates: np.ndarray, null_value: float = 0.0,
                      alternative: str = "two-sided") -> float:
    """p-value of H0: theta = null_value from bootstrap replicates, with the null imposed by recentring.

    Args:
        estimate: theta_hat.
        replicates: theta* from the bootstrap.
        null_value: theta_0.
        alternative: 'two-sided', 'greater' (H1: theta > theta_0) or 'less'.

    Returns:
        ``(1 + #extreme) / (1 + B)``, never exactly zero.
    """
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")
    centred = replicates - estimate
    gap = estimate - null_value
    if alternative == "two-sided":
        extreme = np.abs(centred) >= abs(gap)
    elif alternative == "greater":
        extreme = centred >= gap
    else:
        extreme = centred <= gap
    return float((1 + extreme.sum()) / (1 + len(replicates)))


def _normal_p(z: float, alternative: str) -> float:
    if alternative == "two-sided":
        return float(2 * sps.norm.sf(abs(z)))
    return float(sps.norm.sf(z) if alternative == "greater" else sps.norm.cdf(z))


def _run(data: np.ndarray, theta_fn, label: str, stat_name: str, squares: bool, alternative: str,
         null_value: float, block_length, n_boot: int, seed: int, alpha: float,
         periods_per_year: float = 52) -> BootstrapResult:
    block = None
    if block_length in (None, "auto"):
        block = select_block_length(data, theta_fn, squares=squares, seed=seed)
        block_length = block.chosen
        if stat_name in ("mean", "sharpe"):
            block.theory = theoretical_se_curve(data, stat_name, block.grid, periods_per_year)
    estimate = float(theta_fn(data[None])[0, 0])
    reps = bootstrap_replicates(data, theta_fn, block_length, n_boot, seed)[:, 0]
    se = float(reps.std(ddof=1))
    ci = tuple(np.quantile(reps, [alpha / 2, 1 - alpha / 2]).tolist())
    p = bootstrap_p_value(estimate, reps, null_value, alternative)
    p_norm = _normal_p((estimate - null_value) / se, alternative) if se > 0 else np.nan
    return BootstrapResult(label, stat_name, estimate, se, ci, p, p_norm, alternative, null_value,
                           int(block_length), data.shape[0], n_boot, alpha, reps, block)


def _stat_name(statistic) -> str:
    return statistic if isinstance(statistic, str) else getattr(statistic, "__name__", "custom")


def bootstrap_test(x: ArrayLike, statistic: Union[str, StatFn] = "mean", alternative: str = "two-sided",
                   null_value: float = 0.0, block_length: Union[int, str, None] = "auto", n_boot: int = 10000,
                   seed: int = 0, alpha: float = 0.05, periods_per_year: float = 52, label: str = "") -> BootstrapResult:
    """Test whether a statistic of one series differs from ``null_value``.

    Typical uses: is the mean weekly IC of a model above zero, is the Sharpe ratio of a strategy above zero.

    Args:
        x: The series. NaN are dropped.
        statistic: 'mean', 'sharpe' or a statistic function (see ``eqdl.stats.statistics``).
        alternative: 'two-sided', 'greater' or 'less' (see the module docstring for the rule).
        null_value: theta_0.
        block_length: Mean block length, or 'auto' for ``select_block_length``.
        n_boot: Number of resamples.
        seed: Random seed.
        alpha: Level of the confidence interval.
        periods_per_year: Annualisation of the Sharpe ratio (252 daily, 52 weekly).
        label: Name used in tables and plots.

    Returns:
        A ``BootstrapResult``.
    """
    stat = resolve_statistic(statistic, periods_per_year)
    data = pd.Series(np.asarray(x, dtype=float) if not isinstance(x, pd.Series) else x).dropna().to_numpy()[:, None]
    name = _stat_name(statistic)
    return _run(data, stat, label or name, name, name == "sharpe", alternative, null_value, block_length,
                n_boot, seed, alpha, periods_per_year)


def paired_bootstrap_test(a: ArrayLike, b: ArrayLike, statistic: Union[str, StatFn] = "mean",
                          alternative: str = "two-sided", null_value: float = 0.0,
                          block_length: Union[int, str, None] = "auto", n_boot: int = 10000, seed: int = 0,
                          alpha: float = 0.05, periods_per_year: float = 52, label: str = "") -> BootstrapResult:
    """Test whether ``statistic(a) - statistic(b)`` differs from ``null_value``, resampling both on the same dates.

    Typical uses: does a new model raise the mean weekly IC over the current one (statistic 'mean' on the two IC
    series), does a new portfolio construction raise the Sharpe ratio (statistic 'sharpe' on the two daily excess
    return series). Pairing keeps the strong correlation between the two series, which makes the test far more
    powerful than comparing two separate confidence intervals.

    Args:
        a: Candidate series. Pandas inputs are aligned on their index and rows with any NaN are dropped.
        b: Reference series.
        statistic: 'mean', 'sharpe' or a statistic function.
        alternative: 'greater' for an A/B adoption test, otherwise 'two-sided'.
        null_value: theta_0 of the difference.
        block_length: Mean block length, or 'auto'.
        n_boot: Number of resamples.
        seed: Random seed.
        alpha: Level of the confidence interval.
        periods_per_year: Annualisation of the Sharpe ratio.
        label: Name used in tables and plots.

    Returns:
        A ``BootstrapResult`` whose estimate is the difference.
    """
    stat = resolve_statistic(statistic, periods_per_year)
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        data = pd.concat([a, b], axis=1).dropna().to_numpy(dtype=float)
    else:
        data = np.column_stack([np.asarray(a, float), np.asarray(b, float)])
        data = data[~np.isnan(data).any(axis=1)]

    def theta_fn(x):
        s = stat(x)
        return (s[..., 0] - s[..., 1])[..., None]

    name = _stat_name(statistic)
    return _run(data, theta_fn, label or f"difference in {name}", name, name == "sharpe", alternative, null_value,
                block_length, n_boot, seed, alpha, periods_per_year)
