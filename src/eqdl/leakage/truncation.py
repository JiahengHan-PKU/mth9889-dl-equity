"""Truncation test: the deterministic check that no output uses data from after its own date."""
from typing import Callable, Dict, Iterable, Union

import numpy as np
import pandas as pd

Frames = Dict[str, pd.DataFrame]
Output = Union[pd.DataFrame, Dict[str, pd.DataFrame]]


def _as_dict(out: Output) -> Dict[str, pd.DataFrame]:
    return out if isinstance(out, dict) else {"output": out}


def _scramble_after(frames: Frames, cut: pd.Timestamp, rng: np.random.Generator) -> Frames:
    """Replace every value dated after ``cut`` by a value drawn from elsewhere in the same column."""
    out = {}
    for name, df in frames.items():
        df = df.copy()
        after = df.index > cut
        if after.any():
            vals = df.to_numpy(copy=True)
            k = after.sum()
            src = rng.integers(0, len(df), size=k)
            vals[after] = vals[src][:, rng.permutation(vals.shape[1])] if vals.ndim == 2 else vals[src]
            df.loc[after] = vals[after]
        out[name] = df
    return out


def truncation_test(fn: Callable[..., Output], frames: Frames, cut_dates: Iterable, lead: int = 0,
                    atol: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Check that outputs on or before each cut date do not change when the future is scrambled.

    For every cut date c, all input rows dated after c are replaced by values drawn at random from other dates and
    other columns, ``fn`` is re-run, and every output row dated on or before ``c - lead`` trading days is compared
    with the original run. A pipeline without look-ahead gives identical values. ``lead`` allows outputs that are
    forward-looking by design (a label of horizon H with execution lag 1 has ``lead = H + 1``).

    Args:
        fn: Builds the outputs from keyword arguments ``**frames``; returns a frame or a dict of frames indexed by
            date.
        frames: Inputs indexed by date (prices, returns, factors...).
        cut_dates: Dates at which the future is scrambled.
        lead: Number of trading days an output may legitimately look ahead.
        atol: Absolute tolerance of the comparison (0 means bit-identical up to NaN positions).
        seed: Seed of the scrambling.

    Returns:
        One row per cut date and output: rows compared, number of changed cells, max absolute change, passed flag.
    """
    rng = np.random.default_rng(seed)
    base = _as_dict(fn(**frames))
    rows = []
    for cut in pd.to_datetime(list(cut_dates)):
        alt = _as_dict(fn(**_scramble_after(frames, cut, rng)))
        for name, ref in base.items():
            idx = ref.index
            pos = idx.searchsorted(cut, side="right") - 1 - lead
            if pos < 0:
                continue
            a = ref.iloc[:pos + 1].to_numpy(dtype=float)
            b = alt[name].reindex(index=idx[:pos + 1], columns=ref.columns).to_numpy(dtype=float)
            nan_diff = np.isnan(a) != np.isnan(b)
            both = ~np.isnan(a) & ~np.isnan(b)
            diff = np.abs(a - b)[both]
            changed = int(nan_diff.sum() + (diff > atol).sum())
            rows.append({"cut": cut.date(), "output": name, "rows_checked": pos + 1, "changed_cells": changed,
                         "max_abs_change": float(diff.max()) if diff.size else 0.0, "passed": changed == 0})
    return pd.DataFrame(rows)
