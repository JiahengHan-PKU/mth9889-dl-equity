"""Data-driven choice of the mean block length, checked against a plateau of the bootstrap standard error."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from arch.bootstrap import optimal_block_length

from eqdl.stats.replicates import ThetaFn, bootstrap_replicates


@dataclass
class BlockLengthResult:
    """Outcome of ``select_block_length``.

    Attributes:
        grid: Candidate mean block lengths.
        se: Bootstrap standard error of the statistic at each candidate.
        politis_white: Politis and White (2004) estimate, as corrected by Patton, Politis and White (2009).
        plateau_start: Smallest candidate from which the standard error stays within ``tol`` of its plateau level,
            or None if no plateau was found.
        plateau_se: Median standard error over the first plateau window, or None.
        plateau_end: Largest candidate such that every candidate from ``plateau_start`` up to it stays within
            ``tol`` of ``plateau_se``, or None.
        chosen: Block length used by the tests: the Politis and White estimate clipped to
            ``[plateau_start, plateau_end]``, so it always lies on the plateau when one exists.
        tol: Relative tolerance that defines the plateau.
        theory: Analytical standard errors on ``grid`` (columns 'newey_west', 'stationary_kernel'), filled by the
            tests for the 'mean' and 'sharpe' statistics.
    """
    grid: np.ndarray
    se: np.ndarray
    politis_white: float
    plateau_start: Optional[int]
    plateau_se: Optional[float]
    plateau_end: Optional[int]
    chosen: int
    tol: float
    theory: Optional[pd.DataFrame] = None

    @property
    def found_plateau(self) -> bool:
        return self.plateau_start is not None


def politis_white_block_length(data: np.ndarray, squares: bool = False) -> float:
    """Largest Politis and White stationary-bootstrap block length over the relevant series.

    The series are every column of ``data``, the difference of the first two columns when there are two, and, if
    ``squares`` is True, the squared demeaned columns (a Sharpe ratio also depends on the persistence of volatility).

    Args:
        data: Array of shape ``(n, k)``.
        squares: Include squared demeaned series.

    Returns:
        The block length in observations, at least 1.
    """
    cols = [data[:, j] for j in range(data.shape[1])]
    if data.shape[1] == 2:
        cols.append(data[:, 0] - data[:, 1])
    if squares:
        cols += [(c - c.mean()) ** 2 for c in list(cols)]
    frame = pd.DataFrame(np.column_stack(cols))
    frame = frame.loc[:, frame.std() > 0]
    if frame.empty:
        return 1.0
    return float(max(1.0, optimal_block_length(frame)["stationary"].max()))


def select_block_length(data: np.ndarray, theta_fn: ThetaFn, squares: bool = False, n_boot: int = 2000,
                        seed: int = 0, tol: float = 0.10, window: int = 4, n_grid: int = 20,
                        max_block: Optional[int] = None) -> BlockLengthResult:
    """Choose the mean block length and verify that it sits on the plateau of the bootstrap standard error.

    Too short blocks break the serial dependence and understate the standard error. Once blocks are long enough,
    the standard error stops changing with the block length (the plateau). Very long blocks leave few blocks and
    make the estimate noisy. The function scans a log-spaced grid from 1 to ``max_block``, finds the first window of
    ``window`` consecutive candidates whose standard errors differ by at most ``tol`` relative to their median
    (the plateau start), extends the plateau while the standard error stays within ``tol`` of that level, and clips
    the Politis and White estimate to the plateau. Without a plateau it falls back to Politis and White.

    Args:
        data: Array of shape ``(n, k)``.
        theta_fn: Statistic of interest, maps ``(..., n, k)`` to ``(..., 1)``.
        squares: Passed to ``politis_white_block_length`` (True for Sharpe ratios).
        n_boot: Resamples per candidate block length.
        seed: Seed shared by all candidates.
        tol: Relative tolerance of the plateau.
        window: Number of consecutive candidates that must agree.
        n_grid: Number of grid points.
        max_block: Largest candidate, default ``1.5 * sqrt(n)``.

    Returns:
        A ``BlockLengthResult``.
    """
    n = data.shape[0]
    max_block = max_block or max(window + 1, int(np.ceil(1.5 * np.sqrt(n))))
    grid = np.unique(np.round(np.geomspace(1, max_block, n_grid)).astype(int))
    se = np.array([bootstrap_replicates(data, theta_fn, b, n_boot, seed)[:, 0].std(ddof=1) for b in grid])
    pw = politis_white_block_length(data, squares)
    plateau_start, plateau_se, plateau_end = None, None, None
    for i in range(len(grid) - window + 1):
        w = se[i:i + window]
        if (w.max() - w.min()) / np.median(w) <= tol:
            plateau_start, plateau_se = int(grid[i]), float(np.median(w))
            j = i
            while j + 1 < len(grid) and abs(se[j + 1] / plateau_se - 1) <= tol:
                j += 1
            plateau_end = int(grid[j])
            break
    if plateau_start is None:
        chosen = int(np.ceil(pw))
    else:
        chosen = int(np.clip(np.ceil(pw), plateau_start, plateau_end))
    return BlockLengthResult(grid, se, pw, plateau_start, plateau_se, plateau_end, chosen, tol)
