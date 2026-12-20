"""The baseline's three PyPortfolioOpt objectives with its constraints, and an explicit failure policy."""
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

OBJECTIVES = ("max_sharpe", "target_risk", "target_return")


@dataclass
class OptimizerConfig:
    """Constraints and settings of the baseline (cells 4 and 26).

    Attributes:
        max_weight: Upper bound per stock (long only).
        sector_cap: Upper bound per sector.
        min_stocks: Fewer usable names returns an empty book.
        gamma: L2 penalty weight (0.1 in the baseline, in per-period units after the fix).
        target_vol: Target volatility per period for target_risk.
        target_ret: Target return per period for target_return.
        on_failure: 'cash' (baseline: an empty book, booked as zero return) or 'min_variance' (fallback with the
            same constraints).
    """
    max_weight: float = 0.02
    sector_cap: float = 0.25
    min_stocks: int = 30
    gamma: float = 0.1
    target_vol: float = 0.15 / np.sqrt(52)
    target_ret: float = 0.10 / 52
    on_failure: str = "cash"


def _frontier(mu: pd.Series, cov: pd.DataFrame, sectors: Dict[str, str], cfg: OptimizerConfig):
    from pypfopt import EfficientFrontier
    from pypfopt.objective_functions import L2_reg

    ef = EfficientFrontier(mu, cov, weight_bounds=(0, cfg.max_weight))
    names = set(sectors[a] for a in mu.index)
    ef.add_sector_constraints({a: sectors[a] for a in mu.index}, {s: 0.0 for s in names},
                              {s: cfg.sector_cap for s in names})
    ef.add_objective(L2_reg, gamma=cfg.gamma)
    return ef


def _clean(ef) -> pd.Series:
    w = pd.Series(ef.clean_weights())
    return w[w > 1e-6]


def optimize(objective: str, mu: pd.Series, cov: pd.DataFrame, sectors: Dict[str, str], rf: float,
             cfg: OptimizerConfig) -> Tuple[pd.Series, str]:
    """Solve one objective as in the baseline and apply the failure policy.

    Args:
        objective: 'max_sharpe', 'target_risk' or 'target_return'.
        mu: Expected returns (index = candidate names).
        cov: Covariance; only names present in both mu and cov are used.
        sectors: Ticker to sector.
        rf: Risk-free rate per period (used by max_sharpe).
        cfg: Constraints and policy.

    Returns:
        (weights, status) with status 'ok', 'too_few_names', 'failed_cash' or 'failed_min_variance'.
    """
    import warnings

    assets = mu.dropna().index.intersection(cov.index)
    if len(assets) < cfg.min_stocks:
        return pd.Series(dtype=float), "too_few_names"
    m, S = mu.loc[assets], cov.loc[assets, assets]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ef = _frontier(m, S, sectors, cfg)
            if objective == "max_sharpe":
                ef.max_sharpe(risk_free_rate=rf)
            elif objective == "target_risk":
                ef.efficient_risk(target_volatility=cfg.target_vol)
            elif objective == "target_return":
                ef.efficient_return(target_return=cfg.target_ret)
            else:
                raise ValueError(objective)
        return _clean(ef), "ok"
    except Exception:
        if cfg.on_failure == "cash":
            return pd.Series(dtype=float), "failed_cash"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ef = _frontier(m, S, sectors, cfg)
                ef.min_volatility()
            return _clean(ef), "failed_min_variance"
        except Exception:
            return pd.Series(dtype=float), "failed_cash"
