"""Feature-set selection inside a training window, without touching the test year.

All rules use only the training days of a fold. The sequential rules (S3a, S3b) split those days into an inner
fit part and the last ``val_days`` days, separated by the label embargo, and judge a candidate by the inner
validation IC of a ridge model.

* ``univariate_significant`` (S2): features whose mean daily IC differs from zero, two-sided stationary bootstrap,
  Benjamini-Hochberg at level q. Returns the features with their IC sign.
* ``tournament_greedy`` (S3a): pairwise paired bootstrap of the sign-aligned univariate ICs among S2, rank by
  number of wins, then add features in that order to a ridge model, keeping each one whose inner-validation IC
  gain has a one-sided p-value below ``alpha``.
* ``forward_stepwise`` (S3b): at each step add the S2 feature with the largest inner-validation IC gain, keep it
  if the one-sided p-value is below ``alpha / remaining``, stop at the first failure.
* ``clustered_stability`` (S4): cluster features by their average cross-sectional correlation, run lasso and
  XGBoost on block subsamples, keep the most frequently selected member of every cluster selected in at least
  ``threshold`` of the subsamples.
"""
from typing import Dict, List, Tuple

import numpy as np
import torch

from eqdl.alpha.walkforward import LABEL_END, rank_ic, ridge_fit_predict, stack
from eqdl.stats import stationary_bootstrap_indices

BLOCK = 21            # mean block length (days): covers the 5-day label overlap and slow IC persistence


def daily_feature_ic(X, y_z, mask, days: np.ndarray, cols: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Pearson IC between each rank-gauss feature and the standardised label, per day: [D, F]."""
    out = []
    for chunk in np.array_split(days, max(1, len(days) // 250)):
        x = torch.as_tensor(np.asarray(X[chunk][:, :, cols]), device=device)
        yy = torch.as_tensor(y_z[chunk], device=device)
        m = torch.as_tensor(mask[chunk], device=device) & (yy != 0)
        mf = m.float()[..., None]
        n = mf.sum(1).clamp(min=1)
        xm = (x * mf).sum(1) / n
        xc = (x - xm[:, None]) * mf
        yc = (yy[..., None] - ((yy[..., None] * mf).sum(1) / n)[:, None]) * mf
        ic = (xc * yc).sum(1) / torch.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1)).clamp(min=1e-12)
        out.append(ic.cpu().numpy())
    return np.concatenate(out)


def _boot_means(ic: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    idx = stationary_bootstrap_indices(len(ic), BLOCK, n_boot, np.random.default_rng(seed))
    t = torch.as_tensor(ic, device="cuda")
    out = []
    for c in np.array_split(np.arange(n_boot), max(1, n_boot // 500)):
        out.append(t[torch.as_tensor(idx[c], device="cuda")].mean(1).cpu().numpy())
    return np.concatenate(out)                                             # [B, F]


def univariate_significant(ic: np.ndarray, q: float = 0.10, n_boot: int = 5000, seed: int = 0):
    """S2. Returns (selected column positions within ``ic``, signs, p-values, replicates)."""
    m = np.nanmean(ic, 0)
    ic = np.nan_to_num(ic - 0.0)
    rep = _boot_means(ic, n_boot, seed)
    p = (1 + (np.abs(rep - m) >= np.abs(m)).sum(0)) / (1 + n_boot)
    order = np.argsort(p)
    k = len(p)
    passed = p[order] <= q * np.arange(1, k + 1) / k                       # Benjamini-Hochberg
    n_sel = (np.flatnonzero(passed).max() + 1) if passed.any() else 0
    sel = np.sort(order[:n_sel])
    return sel, np.sign(m), p, rep


def _val_ic(panel, fit_days, val_days, cols, lam) -> np.ndarray:
    Xtr, ytr, _ = stack(panel.X, panel.y_z, panel.mask, fit_days, cols)
    Xv, _, idx = stack(panel.X, panel.y_z, panel.mask, val_days, cols, need_label=False)
    s = np.full(panel.mask.shape, np.nan, dtype=np.float32)
    s[idx[:, 0], idx[:, 1]] = ridge_fit_predict(Xtr, ytr, Xv, lam)
    d = torch.as_tensor
    return rank_ic(d(s[val_days], device="cuda"), d(panel.y[val_days], device="cuda"),
                   d(panel.mask[val_days], device="cuda")).cpu().numpy()


def _gain_p(new: np.ndarray, old: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """One-sided p-value that mean(new - old) > 0: normal approximation with the stationary-bootstrap standard
    error. The normal form resolves the very small Bonferroni thresholds of the stepwise rule, which a
    resampling count of ``n_boot`` cannot (its smallest p-value is 1 / (n_boot + 1))."""
    from scipy.stats import norm
    d = np.nan_to_num(new - old)
    est = d.mean()
    idx = stationary_bootstrap_indices(len(d), BLOCK, n_boot, np.random.default_rng(seed))
    se = d[idx].mean(1).std()
    return est, float(norm.sf(est / se)) if se > 0 else (0.0 if est > 0 else 1.0)


def inner_split(train: np.ndarray, val_days: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    val = train[-val_days:]
    fit = train[train + LABEL_END < val[0]]
    return fit, val


def tournament_greedy(panel, train, cand: np.ndarray, rep: np.ndarray, signs: np.ndarray, lam: float = 1.0,
                      alpha: float = 0.05) -> Tuple[List[int], List[dict]]:
    """S3a. ``cand`` are feature columns, ``rep`` their bootstrap mean-IC replicates [B, len(cand)]."""
    r = rep * signs                                                         # sign-aligned replicates
    obs = r.mean(0)                                                         # bootstrap mean, equal to the estimate
    diff = r[:, :, None] - r[:, None, :]                                    # [B, k, k] paired replicates
    d_obs = obs[:, None] - obs[None, :]
    p = (1 + ((diff - d_obs) >= d_obs).sum(0)) / (1 + len(r))
    wins = (p < 0.05).sum(1)
    order = np.lexsort((-obs, -wins))
    fit, val = inner_split(train)
    chosen, path = [], []
    cur = np.zeros(len(val))
    for j in order:
        trial = chosen + [int(cand[j])]
        ic = _val_ic(panel, fit, val, np.array(trial), lam)
        gain, pv = _gain_p(ic, cur)
        keep = pv < alpha
        path.append({"feature": int(cand[j]), "wins": int(wins[j]), "gain": gain, "p": pv, "kept": bool(keep),
                     "ic": float(np.nanmean(ic))})
        if keep:
            chosen, cur = trial, ic
    return chosen, path


def forward_stepwise(panel, train, cand: np.ndarray, lam: float = 1.0, alpha: float = 0.05,
                     max_steps: int = 40) -> Tuple[List[int], List[dict]]:
    """S3b. Conditional forward selection with a Bonferroni-adjusted one-sided paired test at every step."""
    fit, val = inner_split(train)
    chosen, path = [], []
    cur = np.zeros(len(val))
    remaining = [int(c) for c in cand]
    while remaining and len(chosen) < max_steps:
        scores = []
        for c in remaining:
            ic = _val_ic(panel, fit, val, np.array(chosen + [c]), lam)
            scores.append((np.nanmean(ic), c, ic))
        best_mean, best, ic = max(scores, key=lambda s: s[0])
        gain, pv = _gain_p(ic, cur)
        keep = pv < alpha / len(remaining)
        path.append({"feature": best, "gain": gain, "p": pv, "threshold": alpha / len(remaining),
                     "kept": bool(keep), "ic": float(best_mean)})
        if not keep:
            break
        chosen.append(best)
        remaining.remove(best)
        cur = ic
    return chosen, path


def feature_correlation(X, mask, days: np.ndarray, cols: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Average cross-sectional correlation of the rank-gauss features over ``days``: [F, F]."""
    C = torch.zeros(len(cols), len(cols), device=device, dtype=torch.float64)
    cnt = 0
    for chunk in np.array_split(days, max(1, len(days) // 100)):
        x = torch.as_tensor(np.asarray(X[chunk][:, :, cols]), device=device, dtype=torch.float64)
        m = torch.as_tensor(mask[chunk], device=device)
        x = x[m]                                                             # rows of the universe
        C += x.T @ x
        cnt += len(x)
    C /= cnt
    d = torch.sqrt(torch.diag(C)).clamp(min=1e-12)
    return (C / d[:, None] / d[None, :]).cpu().numpy()


def _stability_job(Xtr, ytr, rows_days, sub_days, alpha_lasso, top_k, seed):
    from sklearn.linear_model import Lasso
    import xgboost as xgb
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        sel = np.isin(rows_days, sub_days)
        las = Lasso(alpha=alpha_lasso, max_iter=2000, tol=1e-3).fit(Xtr[sel], ytr[sel])
        bst = xgb.train(dict(objective="reg:squarederror", tree_method="hist", max_depth=4, eta=0.1,
                             subsample=0.8, colsample_bytree=0.5, min_child_weight=200, nthread=1, seed=seed),
                        xgb.DMatrix(Xtr[sel], label=ytr[sel]), num_boost_round=60)
        gain = bst.get_score(importance_type="gain")
        imp = np.zeros(Xtr.shape[1])
        for k, v in gain.items():
            imp[int(k[1:])] = v
        top = np.zeros(Xtr.shape[1], bool)
        top[np.argsort(-imp)[:top_k]] = imp[np.argsort(-imp)[:top_k]] > 0
        return np.abs(las.coef_) > 0, top


def clustered_stability(panel, train, cols: np.ndarray, n_sub: int = 50, threshold: float = 0.7,
                        corr_cut: float = 0.7, top_k: int = 30, n_jobs: int = 16, seed: int = 0):
    """S4. Returns (chosen columns, per-feature lasso and XGBoost selection frequencies, cluster labels)."""
    from joblib import Parallel, delayed
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.linear_model import lasso_path

    C = feature_correlation(panel.X, panel.mask, train, cols)
    D = 1 - np.abs(C)
    np.fill_diagonal(D, 0)
    labels = fcluster(linkage(squareform(D, checks=False), "average"), t=1 - corr_cut, criterion="distance")
    Xtr, ytr, idx = stack(panel.X, panel.y_z, panel.mask, train, cols)
    rows_days = idx[:, 0]
    # lasso penalty: the one selecting about top_k features on the full window
    sub = np.random.default_rng(seed).choice(len(ytr), size=min(40000, len(ytr)), replace=False)
    alphas, coefs, _ = lasso_path(Xtr[sub], ytr[sub], n_alphas=30, eps=1e-3)
    nnz = (np.abs(coefs) > 0).sum(0)
    alpha_l = alphas[np.argmin(np.abs(nnz - top_k))]
    rng = np.random.default_rng(seed)
    subs = []
    for _ in range(n_sub):                                                 # contiguous half-window blocks
        idx_d = stationary_bootstrap_indices(len(train), 63, 1, rng)[0][: len(train) // 2]
        subs.append(np.unique(train[idx_d]))
    res = Parallel(n_jobs=n_jobs)(delayed(_stability_job)(Xtr, ytr, rows_days, s, alpha_l, top_k, seed + i)
                                  for i, s in enumerate(subs))
    f_lasso = np.mean([r[0] for r in res], 0)
    f_xgb = np.mean([r[1] for r in res], 0)
    freq = np.maximum(f_lasso, f_xgb)
    chosen = []
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        best = members[np.argmax(freq[members])]
        if freq[best] >= threshold:
            chosen.append(int(cols[best]))
    return chosen, f_lasso, f_xgb, labels
