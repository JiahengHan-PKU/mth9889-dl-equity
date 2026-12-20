"""Annual walk-forward schedule, fast GPU rank IC, and the two fast benchmark models (ridge, XGBoost).

Schedule. For test year Y the decisions are the trading days of Y inside the period. The model is fitted on the
days of the preceding ``train_years`` whose label window (close of t+1 to close of t+6) ends before the first
decision day: t + 6 < first decision. ``check_embargo`` asserts this for every fit.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

LABEL_END = 6                  # label of day t is known at the close of t + 6


@dataclass
class Fold:
    """One refit: training days, optional inner validation days, and test days (positions on the calendar)."""
    year: int
    train: np.ndarray
    test: np.ndarray
    val: Optional[np.ndarray] = None


def check_embargo(train: np.ndarray, first_decision: int) -> None:
    assert train.max() + LABEL_END < first_decision, "training label not known at the first decision"


def annual_folds(dates: pd.DatetimeIndex, start: str, end: str, train_years: int = 5,
                 val_days: int = 0) -> List[Fold]:
    """Annual refits over [start, end]. With ``val_days`` > 0, the last days of each training window (after an
    embargo of ``LABEL_END`` days) form an inner validation set and are removed from training."""
    folds = []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    for y in range(s.year, e.year + 1):
        test = np.flatnonzero((dates >= max(s, pd.Timestamp(f"{y}-01-01"))) & (dates <= min(e, pd.Timestamp(f"{y}-12-31"))))
        if len(test) == 0:
            continue
        first = test[0]
        lo = int(dates.searchsorted(pd.Timestamp(f"{y - train_years}-01-01")))
        train = np.arange(lo, first - LABEL_END)
        check_embargo(train, first)
        val = None
        if val_days:
            val = train[-val_days:]
            train = train[train + LABEL_END < val[0]]
        folds.append(Fold(y, train, test, val))
    return folds


def rank_ic(score: torch.Tensor, label: torch.Tensor, mask: torch.Tensor, min_names: int = 20) -> torch.Tensor:
    """Daily Spearman correlation between score and label among valid names. Inputs [D, N]; output [D] (NaN if
    fewer than ``min_names``)."""
    ok = mask & torch.isfinite(score) & torch.isfinite(label)

    def ranks(x):
        f = torch.where(ok, x, torch.full_like(x, float("inf")))
        o = f.argsort(-1)
        r = torch.empty_like(o)
        r.scatter_(-1, o, torch.arange(x.shape[-1], device=x.device).expand_as(o).contiguous())
        return r.to(torch.float64)

    rs, rl = ranks(score), ranks(label)
    n = ok.sum(-1).to(torch.float64)
    okf = ok.to(torch.float64)
    ms, ml = (rs * okf).sum(-1) / n.clamp(min=1), (rl * okf).sum(-1) / n.clamp(min=1)
    cs, cl = (rs - ms[:, None]) * okf, (rl - ml[:, None]) * okf
    ic = (cs * cl).sum(-1) / torch.sqrt((cs ** 2).sum(-1) * (cl ** 2).sum(-1)).clamp(min=1e-12)
    return torch.where(n >= min_names, ic, torch.full_like(ic, float("nan")))


def ic_series(scores: np.ndarray, y: np.ndarray, mask: np.ndarray, dates: pd.DatetimeIndex,
              days: np.ndarray, device: str = "cuda") -> pd.Series:
    """Daily rank IC on the given day positions as a dated series."""
    s = torch.as_tensor(scores[days], device=device, dtype=torch.float32)
    l = torch.as_tensor(y[days], device=device, dtype=torch.float32)
    m = torch.as_tensor(mask[days], device=device)
    return pd.Series(rank_ic(s, l, m).cpu().numpy(), index=dates[days])


def stack(X: np.ndarray, y_z: np.ndarray, mask: np.ndarray, days: np.ndarray, cols: np.ndarray,
          need_label: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows (day, stock) of the universe with a label: features [R, F], target [R], and (day, stock) indices."""
    m = mask[days].copy()
    if need_label:
        m &= y_z[days] != 0
    d, n = np.nonzero(m)
    return np.ascontiguousarray(X[days[d], n][:, cols]), y_z[days[d], n], np.stack([days[d], n], 1)


def periodic_folds(dates: pd.DatetimeIndex, start: str, end: str, train_years: int = 8,
                   months: int = 12) -> List[Fold]:
    """Refits every ``months`` months over [start, end]; each fold trains on the ``train_years`` years before its
    first test day (minus the label embargo). ``Fold.year`` is the calendar year of the test block, so the yearly
    feature sets selected at the start of that year are used."""
    folds = []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    edges = pd.date_range(s.to_period("M").to_timestamp(), e + pd.offsets.MonthBegin(1), freq=f"{months}MS")
    for a, b in zip(edges[:-1], edges[1:]):
        test = np.flatnonzero((dates >= max(a, s)) & (dates < b) & (dates <= e))
        if len(test) == 0:
            continue
        first = test[0]
        lo = int(dates.searchsorted(dates[first] - pd.DateOffset(years=train_years)))
        train = np.arange(lo, first - LABEL_END)
        check_embargo(train, first)
        folds.append(Fold(int(dates[first].year), train, test))
    return folds


def ridge_fit_predict(Xtr, ytr, Xte, lam: float, device: str = "cuda") -> np.ndarray:
    """Ridge with intercept, penalty ``lam`` times the number of rows (features are already standardised)."""
    A = torch.as_tensor(Xtr, device=device, dtype=torch.float64)
    b = torch.as_tensor(ytr, device=device, dtype=torch.float64)
    mu = A.mean(0)
    A = A - mu
    G = A.T @ A + lam * len(A) * torch.eye(A.shape[1], device=device, dtype=torch.float64)
    w = torch.linalg.solve(G, A.T @ (b - b.mean()))
    P = torch.as_tensor(Xte, device=device, dtype=torch.float64)
    return ((P - mu) @ w).cpu().numpy().astype(np.float32)


XGB_PARAMS = dict(objective="reg:squarederror", tree_method="hist", device="cuda", max_depth=5, eta=0.05,
                  subsample=0.8, colsample_bytree=0.5, min_child_weight=200, reg_lambda=10.0, nthread=4)


def xgb_fit_predict(Xtr, ytr, Xte, rounds: int = 300, params: Optional[dict] = None, seed: int = 0) -> np.ndarray:
    import xgboost as xgb
    p = dict(XGB_PARAMS, seed=seed, **(params or {}))
    bst = xgb.train(p, xgb.DMatrix(Xtr, label=ytr), num_boost_round=rounds)
    return bst.predict(xgb.DMatrix(Xte)).astype(np.float32)


def walk_forward_scores(panel, folds: List[Fold], cols_by_year: Dict[int, np.ndarray], model: str,
                        lam: float = 1.0, rounds: int = 300) -> np.ndarray:
    """Out-of-sample scores [T, N] of ridge or XGBoost, refitted once per fold on that fold's feature columns."""
    T, N = panel.mask.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for f in folds:
        cols = cols_by_year[f.year]
        Xtr, ytr, _ = stack(panel.X, panel.y_z, panel.mask, f.train, cols)
        Xte, _, idx = stack(panel.X, panel.y_z, panel.mask, f.test, cols, need_label=False)
        if model == "ridge":
            p = ridge_fit_predict(Xtr, ytr, Xte, lam)
        else:
            p = xgb_fit_predict(Xtr, ytr, Xte, rounds)
        out[idx[:, 0], idx[:, 1]] = p
    return out
