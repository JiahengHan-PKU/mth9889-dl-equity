"""GPU-resident daily tensors for the deep alpha models and the batch builder.

Each day is one cross-section of at most 100 stocks (the universe). ``DayData.batch(days)`` returns today's
features [B, 100, F], the last L days of the sequence channels [B, 100, L, C], the universe mask, the
standardised label and, when available, the volatility target and the adjacency for relation models.

Sequence channels are cross-sectional rank-gauss transforms of the daily FF5 residual, the daily total return and
the daily change in log dollar volume, so every channel is comparable across stocks and days.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch

from eqdl.alpha.panel import AlphaPanel, rank_gauss
from eqdl.data import build_dataset

MAX_N = 100


@dataclass
class DayData:
    X: torch.Tensor          # [T, N_all, F_all] float16
    S: torch.Tensor          # [T, N_all, C]
    idx: torch.Tensor        # [T, MAX_N] stock positions of the universe, padded with 0
    valid: torch.Tensor      # [T, MAX_N] bool
    y_z: torch.Tensor        # [T, N_all]
    has_y: torch.Tensor      # [T, N_all] bool
    vol_z: torch.Tensor      # [T, N_all] standardised log realised volatility over the label window
    adj: Optional[torch.Tensor] = None   # [T, N_all, N_all] bool, built on demand
    cols: Optional[torch.Tensor] = None  # feature columns in use

    def set_columns(self, cols: np.ndarray):
        self.cols = torch.as_tensor(np.asarray(cols), device=self.X.device)

    def batch(self, days: torch.Tensor, seq_len: int = 0):
        idx = self.idx[days]                                   # [B, 100]
        m = self.valid[days]
        dd = days[:, None].expand_as(idx)
        x = self.X[dd, idx][..., self.cols].float()
        seq = None
        if seq_len:
            lag = torch.arange(seq_len - 1, -1, -1, device=days.device)
            tt = (days[:, None] - lag[None, :]).clamp(min=0)    # [B, L]
            seq = self.S[tt[:, None, :].expand(-1, MAX_N, -1), idx[:, :, None].expand(-1, -1, seq_len)]
        y = self.y_z[dd, idx]
        hy = self.has_y[dd, idx] & m
        v = self.vol_z[dd, idx]
        adj = None
        if self.adj is not None:
            a = self.adj[days]                                 # [B, N_all, N_all]
            adj = a[torch.arange(len(days), device=days.device)[:, None, None], idx[:, :, None], idx[:, None, :]]
        return x, seq, m, y, hy, v, adj


def build_day_data(panel: AlphaPanel, device: str = "cuda") -> DayData:
    ds = build_dataset()
    tick = panel.tickers
    T, N = panel.mask.shape
    mask = torch.as_tensor(panel.mask, device=device)
    # universe positions per day
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :MAX_N]
    valid = torch.gather(mask, 1, order)
    idx = torch.where(valid, order, torch.zeros_like(order))
    # sequence channels
    ret = ds.panel.total_return[tick].to_numpy(np.float32)
    dv = np.log(ds.panel.dollar_volume[tick].to_numpy(np.float64).clip(min=1.0))
    ddv = np.vstack([np.full((1, N), np.nan), np.diff(dv, axis=0)]).astype(np.float32)
    res = ds.resid[tick].to_numpy(np.float32)
    S = torch.stack([rank_gauss(torch.as_tensor(a, device=device), mask) for a in (res, ret, ddv)], -1)
    # volatility target: log realised volatility over the label window t+2..t+6, standardised per day
    r2 = pd.DataFrame(ret ** 2).rolling(5, min_periods=4).sum().shift(-6).to_numpy(np.float32)
    lv = np.log(np.sqrt(r2) + 1e-4)
    lv = np.where(panel.mask, lv, np.nan)
    lvt = torch.as_tensor(np.nan_to_num(lv, nan=0.0), device=device)
    okv = torch.as_tensor(np.isfinite(lv), device=device)
    n = okv.sum(1, keepdim=True).clamp(min=1)
    mu = (lvt * okv).sum(1, keepdim=True) / n
    sd = torch.sqrt((((lvt - mu) * okv) ** 2).sum(1, keepdim=True) / n).clamp(min=1e-6)
    vol_z = torch.where(okv, (lvt - mu) / sd, torch.zeros_like(lvt))
    X = torch.as_tensor(np.asarray(panel.X), device=device).to(torch.float16)
    y_z = torch.as_tensor(panel.y_z, device=device)
    has_y = torch.as_tensor(np.isfinite(panel.y), device=device)
    return DayData(X, S, idx, valid, y_z, has_y, vol_z)


def correlation_graph(panel: AlphaPanel, k: int = 6, window: int = 252, refresh: int = 21,
                      device: str = "cuda") -> torch.Tensor:
    """Adjacency per day: same GICS industry group (sector as fallback) or among the k most correlated stocks by
    trailing ``window``-day FF5 residual correlation, estimated on days strictly before the refresh day and held
    for ``refresh`` days."""
    from eqdl.data import load_metadata
    ds = build_dataset()
    tick = panel.tickers
    meta = load_metadata().reindex(tick)
    grp = meta["industry"].fillna(meta["sector"])
    codes = torch.as_tensor(pd.factorize(grp.fillna("NA"))[0], device=device)
    same = codes[:, None] == codes[None, :]
    res = torch.as_tensor(np.nan_to_num(ds.resid[tick].to_numpy(np.float32)), device=device)
    T, N = res.shape
    adj = torch.zeros(T, N, N, dtype=torch.bool, device=device)
    eye = torch.eye(N, dtype=torch.bool, device=device)
    cur = same & ~eye
    for t in range(T):
        if t >= window and t % refresh == 0:
            w = res[t - window:t]                               # days before t only
            w = (w - w.mean(0)) / w.std(0).clamp(min=1e-8)
            c = (w.T @ w) / window
            c = c.masked_fill(eye, -2.0)
            top = c.topk(k, dim=1).indices
            knn = torch.zeros(N, N, dtype=torch.bool, device=device)
            knn.scatter_(1, top, True)
            cur = (same | knn | knn.T) & ~eye
        adj[t] = cur
    return adj
