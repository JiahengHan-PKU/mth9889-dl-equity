"""Alpha research on the daily panel: feature tensor, annual walk-forward, fast benchmarks, factor selection."""
from eqdl.alpha.panel import AlphaPanel, build_alpha_panel, rank_gauss
from eqdl.alpha.walkforward import (Fold, annual_folds, check_embargo, ic_series, rank_ic, ridge_fit_predict,
                                    stack, walk_forward_scores, xgb_fit_predict)

__all__ = ["AlphaPanel", "Fold", "annual_folds", "build_alpha_panel", "check_embargo", "ic_series", "rank_gauss",
           "rank_ic", "ridge_fit_predict", "stack", "walk_forward_scores", "xgb_fit_predict"]
