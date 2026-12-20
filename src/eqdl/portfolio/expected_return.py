"""From a model score to the expected return vector passed to the optimiser."""
import numpy as np
import pandas as pd


def zscore_mu(score: pd.Series) -> pd.Series:
    """The baseline (cell 29): the cross-sectional z-score itself, used as if it were a per-period return."""
    s = score.dropna()
    return (s - s.mean()) / s.std()


def return_unit_mu(score: pd.Series, beta_mkt: pd.Series, resid_vol: pd.Series, rf: float, periods: float,
                   ic: float = 0.02, equity_premium: float = 0.05) -> pd.Series:
    """Expected return per holding period in return units (Grinold and Kahn's alpha = IC x volatility x score).

    ``mu_i = rf + beta_i * pi / periods + IC * sigma_i * z_i``, where z is the cross-sectional z-score of the model
    score, sigma_i the residual volatility over one holding period and pi a fixed annual equity premium. The IC and
    the premium are fixed a priori (no estimation on returns), so the conversion adds no look-ahead and no tilt
    towards whatever factor did well recently.

    Args:
        score: Model score per stock.
        beta_mkt: Market beta per stock (known at t).
        resid_vol: Residual volatility per stock over one holding period.
        rf: Risk-free rate over one holding period.
        periods: Holding periods per year (52 for one week).
        ic: Assumed information coefficient of the score.
        equity_premium: Annual market risk premium.

    Returns:
        Expected holding-period return per stock, names with any missing input dropped.
    """
    z = zscore_mu(score)
    df = pd.concat([z, beta_mkt, resid_vol], axis=1, keys=["z", "b", "s"]).dropna()
    return rf + df["b"] * equity_premium / periods + ic * df["s"] * df["z"]
