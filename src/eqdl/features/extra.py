"""Two extra feature groups suggested by the assignment, built on the alpha panel's calendar and tickers.

``interact``: FF5 factor exposures interacted with market-regime indicators. Each rolling FF5 beta (known at the
close of t) is rank-gaussianised across the day's universe and multiplied by a regime indicator of day t. The
product is *not* re-ranked, because a cross-sectional rank would remove the daily regime multiplier. Regimes,
both standardised by their own trailing three-year mean and standard deviation (at least one year, days strictly
before t):

    vol    log realised volatility of the market excess return over the last 21 days
    trend  cumulative market excess return over the last 63 days

``cluster``: local clustering coefficients from a residual-correlation network of the day's universe. Every 21
days the trailing 252-day FF5 residual correlation of the universe names is estimated on days strictly before the
refresh day. Two coefficients per node are held until the next refresh: the binary coefficient of the symmetric
k-nearest-neighbour graph (k = 6, the graph of the GAT relation module) and the weighted coefficient of Onnela et
al. (2005) on absolute correlations. Both are rank-gaussianised across the day's universe.

Use ``load_extra(panel, groups)`` to append the groups to an ``AlphaPanel``. The run scripts do this when the
environment variable ``EQDL_EXTRA`` lists group names (comma separated), so worker processes see it too.
"""
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

from eqdl.paths import DATA_INTERIM

CACHE = DATA_INTERIM / "extra_features"
FF_NAMES = ("mkt", "smb", "hml", "rmw", "cma")


def _regime(x: pd.Series) -> pd.Series:
    prev = x.shift(1)
    mu = prev.rolling(756, min_periods=252).mean()
    sd = prev.rolling(756, min_periods=252).std()
    return ((x - mu) / sd).clip(-4, 4)


def interaction_features(panel) -> Tuple[List[str], np.ndarray]:
    from eqdl.alpha.panel import rank_gauss
    from eqdl.data import build_dataset
    ds = build_dataset()
    mkt = ds.panel.ff["Mkt-RF"].reindex(panel.dates)
    regimes = {"vol": _regime(np.log(mkt.rolling(21, min_periods=15).std())),
               "trend": _regime(mkt.rolling(63, min_periods=45).sum())}
    ti = ds.loadings.tickers.get_indexer(panel.tickers)
    di = ds.loadings.dates.get_indexer(panel.dates)
    beta = ds.loadings.beta[di][:, ti]                                      # [T, N, 5]
    m = torch.as_tensor(panel.mask, device="cuda")
    names, cols = [], []
    for k, f in enumerate(FF_NAMES):
        z = rank_gauss(torch.as_tensor(beta[..., k].astype(np.float32), device="cuda"), m).cpu().numpy()
        for r, s in regimes.items():
            names.append(f"ix_beta_{f}_x_{r}")
            cols.append(z * np.nan_to_num(s.to_numpy(np.float32))[:, None])
    return names, np.stack(cols, -1)


def _clustering(c: np.ndarray, k: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c)
    a = np.abs(c)
    np.fill_diagonal(a, 0.0)
    top = np.argsort(-a, 1)[:, :k]
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), k), top.ravel()] = 1.0
    A = np.maximum(A, A.T)
    deg = A.sum(1)
    tri = np.einsum("ij,jk,ki->i", A, A, A)
    c_bin = np.where(deg > 1, tri / np.maximum(deg * (deg - 1), 1), 0.0)
    W = a / a.max()
    W3 = np.cbrt(W)
    c_w = np.einsum("ij,jk,ki->i", W3, W3, W3) / np.maximum((n - 1) * (n - 2), 1)
    return c_bin, c_w


def cluster_features(panel, window: int = 252, refresh: int = 21) -> Tuple[List[str], np.ndarray]:
    from eqdl.alpha.panel import rank_gauss
    res = panel.resid
    T, N = panel.mask.shape
    raw = np.full((T, N, 2), np.nan, np.float32)
    cur = None
    for t in range(T):
        if t >= window and t % refresh == 0:
            idx = np.flatnonzero(panel.mask[t])
            w = res[t - window:t][:, idx]                                   # days before t only
            ok = (w != 0).sum(0) >= 200
            idx, w = idx[ok], w[:, ok]
            if len(idx) < 20:
                continue
            w = (w - w.mean(0)) / w.std(0).clip(1e-8)
            cb, cw = _clustering(w.T @ w / window)
            cur = (idx, np.stack([cb, cw], 1))
        if cur is not None:
            raw[t, cur[0]] = cur[1]
    m = torch.as_tensor(panel.mask, device="cuda")
    out = np.stack([rank_gauss(torch.as_tensor(raw[..., j], device="cuda"), m).cpu().numpy() for j in range(2)], -1)
    return ["net_clust_knn6", "net_clust_weighted"], out


BUILDERS = {"interact": interaction_features, "cluster": cluster_features}


def extra_group(panel, group: str) -> Tuple[List[str], np.ndarray]:
    f = CACHE / f"{group}.npz"
    if f.exists():
        z = np.load(f)
        return list(z["names"]), z["X"]
    names, X = BUILDERS[group](panel)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, names=np.asarray(names), X=X.astype(np.float32))
    return names, X.astype(np.float32)


def load_extra(panel, groups=None):
    """Append extra feature groups (default: ``EQDL_EXTRA``) to ``panel.X`` and ``panel.names`` in place."""
    groups = groups if groups is not None else [g for g in os.environ.get("EQDL_EXTRA", "").split(",") if g]
    if not groups:
        return panel
    blocks, names = [np.asarray(panel.X)], list(panel.names)
    for g in groups:
        n, X = extra_group(panel, g)
        blocks.append(X)
        names += n
    panel.X = np.concatenate(blocks, -1)
    panel.names = names
    panel.source = list(panel.source) + ["extra"] * (len(names) - len(panel.source))
    return panel
