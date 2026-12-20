"""The instructor's ML ensemble (ElasticNetCV, RandomForest, XGBoost, simple average) with walk-forward training.

Each retrain at decision position t uses the rows of positions in ``[t - window, t)`` whose label window has ended
by the close of t (``label_end[s] <= t``). An assertion enforces this for every retrain, so a label that is not yet
known at t can never enter the fit. Retrains run in parallel processes, each single-threaded.
"""
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


@dataclass
class EnsembleConfig:
    """Hyperparameters of the baseline (cell 22), unchanged."""
    l1_ratio: tuple = (0.1, 0.5, 0.7, 0.9, 0.95, 0.99)
    rf_trees: int = 100
    rf_depth: int = 10
    rf_leaf: int = 20
    xgb_trees: int = 100
    xgb_depth: int = 6
    xgb_lr: float = 0.1
    seed: int = 42


def _fit_predict(X: np.ndarray, y: np.ndarray, X_pred: np.ndarray, cfg: EnsembleConfig) -> np.ndarray:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import ElasticNetCV
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    X, X_pred, y = X.astype(np.float64), X_pred.astype(np.float64), y.astype(np.float64)   # float32 breaks ENetCV's Gram check
    scaler = StandardScaler().fit(X)
    Xs, Ps = scaler.transform(X), scaler.transform(X_pred)
    models = [ElasticNetCV(l1_ratio=list(cfg.l1_ratio), cv=5, max_iter=10000, n_jobs=1),
              RandomForestRegressor(n_estimators=cfg.rf_trees, max_depth=cfg.rf_depth, min_samples_leaf=cfg.rf_leaf,
                                    n_jobs=1, random_state=cfg.seed),
              xgb.XGBRegressor(n_estimators=cfg.xgb_trees, max_depth=cfg.xgb_depth, learning_rate=cfg.xgb_lr,
                               subsample=0.8, colsample_bytree=0.8, random_state=cfg.seed, n_jobs=1,
                               tree_method="hist")]
    preds = []
    for m in models:
        m.fit(Xs, y)
        preds.append(m.predict(Ps))
    return np.mean(preds, axis=0)


def _rows(X: np.ndarray, y: Optional[np.ndarray], mask: np.ndarray, positions: np.ndarray):
    """Stack (position, stock) rows with complete features (and label) inside the mask."""
    Xp = X[positions]                                    # p x N x F
    ok = mask[positions] & np.isfinite(Xp).all(axis=2)
    if y is not None:
        ok &= np.isfinite(y[positions])
        return Xp[ok], y[positions][ok]
    return Xp[ok], ok


def _retrain_task(t: int, X, y, mask, label_end, window: int, predict_positions: np.ndarray,
                  cfg: EnsembleConfig, min_rows: int):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):                     # one core per worker, no BLAS oversubscription
        return _retrain_body(t, X, y, mask, label_end, window, predict_positions, cfg, min_rows)


def _retrain_body(t: int, X, y, mask, label_end, window: int, predict_positions: np.ndarray,
                  cfg: EnsembleConfig, min_rows: int):
    train_pos = np.arange(max(0, t - window), t)
    train_pos = train_pos[label_end[train_pos] <= t]
    assert np.all(label_end[train_pos] <= t), "training label not known at the decision date"
    Xtr, ytr = _rows(X, y, mask, train_pos)
    if len(ytr) < min_rows:
        return []
    targets = []                                          # (position, stock columns, feature rows)
    for p in predict_positions:
        Xp, ok = _rows(X, None, mask, np.array([p]))
        if len(Xp):
            targets.append((p, np.flatnonzero(ok[0]), Xp))
    if not targets:
        return []
    pred = _fit_predict(Xtr, ytr, np.concatenate([x for _, _, x in targets]), cfg)   # one fit per retrain
    res, k = [], 0
    for p, cols, Xp in targets:
        res.append((p, cols, pred[k:k + len(Xp)]))
        k += len(Xp)
    return res


def walk_forward(features: Dict[str, pd.DataFrame], label: pd.DataFrame, mask: pd.DataFrame,
                 label_end: np.ndarray, decision_positions: Sequence[int], window: int, retrain_every: int = 1,
                 cfg: EnsembleConfig = EnsembleConfig(), n_jobs: Optional[int] = None,
                 min_rows: int = 80) -> pd.DataFrame:
    """Walk-forward predictions of the baseline ensemble.

    Args:
        features: Feature name to frame, all on the same index and columns as ``label``.
        label: Training target per row (already standardised if desired).
        mask: Boolean rows that may be used for training and prediction (universe and data availability).
        label_end: For every row position s, the position by whose close the label of s is fully known.
        decision_positions: Positions at which predictions are needed, increasing.
        window: Training window in rows (positions).
        retrain_every: Retrain at every k-th decision position; predictions in between reuse the last fit.
        cfg: Model hyperparameters.
        n_jobs: Parallel single-threaded processes, default all CPUs.
        min_rows: Minimum training rows.

    Returns:
        Dates x tickers frame of scores, NaN outside the decision dates.
    """
    names = list(features)
    X = np.stack([features[n].to_numpy(dtype=np.float32) for n in names], axis=2)
    y = label.to_numpy(dtype=np.float32)
    m = mask.reindex(index=label.index, columns=label.columns).fillna(False).to_numpy(dtype=bool)
    dec = np.asarray(decision_positions)
    groups = [dec[i:i + retrain_every] for i in range(0, len(dec), retrain_every)]
    n_jobs = n_jobs or os.cpu_count() or 4
    results = Parallel(n_jobs=n_jobs, batch_size=1)(
        delayed(_retrain_task)(int(g[0]), X, y, m, label_end, window, g, cfg, min_rows) for g in groups)
    scores = np.full(y.shape, np.nan)
    for res in results:
        for p, cols, pred in res:
            scores[p, cols] = pred
    return pd.DataFrame(scores, label.index, label.columns)
