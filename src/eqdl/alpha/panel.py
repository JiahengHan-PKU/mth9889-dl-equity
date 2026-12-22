"""Daily feature tensor for alpha research: every candidate feature, rank-gaussianised inside the universe.

All arrays are restricted to the tickers that are ever in the point-in-time top 100 and live on the GPU when
requested. Shapes: ``X`` [T, N, F], ``mask`` [T, N] (in the universe that day), ``y`` [T, N] (the label of
equation (1), raw), ``y_z`` [T, N] (label standardised within the universe each day, used as training target),
``resid`` [T, N] (realised daily FF5 residual, for sequence models).
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

from eqdl.data import build_dataset
from eqdl.features import rolling_weekly_features
from eqdl.paths import DATA_INTERIM

POOL = DATA_INTERIM / "factor_pool"
CACHE = DATA_INTERIM / "alpha_panel"


@dataclass
class AlphaPanel:
    """Feature tensor and labels on the daily calendar (numpy, float32)."""
    dates: pd.DatetimeIndex
    tickers: pd.Index
    names: List[str]
    source: List[str]                # 'baseline' or the Hao family of each feature
    X: np.ndarray                    # [T, N, F] rank-gauss in the universe, 0 elsewhere
    mask: np.ndarray                 # [T, N] bool, universe membership
    y: np.ndarray                    # [T, N] label (NaN when unknown)
    y_z: np.ndarray                  # [T, N] standardised label, 0 outside the universe or when unknown
    resid: np.ndarray                # [T, N] realised daily residual, 0 when missing

    def columns(self, names: List[str]) -> np.ndarray:
        idx = {n: i for i, n in enumerate(self.names)}
        return np.array([idx[n] for n in names])


def rank_gauss(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-sectional rank-gauss transform along the last axis among entries with ``mask`` and finite values.

    Args:
        x: [..., N] values.
        mask: [..., N] eligibility.

    Returns:
        Same shape, standard-normal scores from the rank (ties broken by order), 0 where not eligible.
    """
    ok = mask & torch.isfinite(x)
    filled = torch.where(ok, x, torch.full_like(x, float("inf")))
    order = filled.argsort(dim=-1)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(x.shape[-1], device=x.device).expand_as(order).contiguous())
    n = ok.sum(-1, keepdim=True).clamp(min=1)
    u = (rank.to(x.dtype) + 0.5) / n
    z = torch.sqrt(torch.tensor(2.0, device=x.device)) * torch.erfinv((2 * u - 1).clamp(-0.999999, 0.999999))
    return torch.where(ok & (n > 2), z, torch.zeros_like(z))


def build_alpha_panel(use_cache: bool = True, device: Optional[str] = None) -> AlphaPanel:
    """Build (or load) the daily feature tensor of the 21 baseline features and Hao's 284 factors.

    ``device`` defaults to CUDA when available, then Apple MPS, then CPU, so the cache can be rebuilt anywhere.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    f = CACHE / "panel.npz"
    if use_cache and f.exists():
        from eqdl.features.extra import load_extra
        z = np.load(f, allow_pickle=True)
        return load_extra(AlphaPanel(pd.DatetimeIndex(z["dates"]), pd.Index(z["tickers"]), list(z["names"]),
                                     list(z["source"]), np.load(CACHE / "X.npy", mmap_mode="r"), z["mask"], z["y"],
                                     z["y_z"], z["resid"]))
    ds = build_dataset()
    U = ds.universe
    tickers = U.columns[U.any()]
    dates = ds.panel.dates
    mask = U[tickers].to_numpy()
    # 21 baseline features on the daily calendar (weekly definitions on the 5-day series ending each day)
    tri = (1 + ds.panel.total_return.fillna(0)).cumprod().where(ds.panel.prices["close"].notna())
    base = rolling_weekly_features(tri[tickers], ds.panel.ff, step=5, start=0)
    names, source, blocks = [], [], []
    for k, v in base.items():
        names.append(k)
        source.append("baseline")
        blocks.append(v.reindex(index=dates, columns=tickers).to_numpy(np.float32))
    meta = pd.read_csv(POOL / "meta.csv")
    axes = np.load(POOL / "axes.npz")
    pool_t = pd.Index(axes["tickers"])
    ci = pool_t.get_indexer(tickers)
    V = np.load(POOL / "values.npy", mmap_mode="r")
    for i, row in meta.iterrows():
        names.append(row["name"])
        source.append(row["family"])
        blocks.append(np.asarray(V[i][:, ci], dtype=np.float32))
    m = torch.as_tensor(mask, device=device)
    CACHE.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(CACHE / "X.npy", mode="w+", dtype=np.float32,
                                  shape=(len(dates), len(tickers), len(names)))
    for j, b in enumerate(blocks):
        X[:, :, j] = rank_gauss(torch.as_tensor(b, device=device), m).cpu().numpy()
    X.flush()
    y = ds.label_resid[tickers].to_numpy(np.float32)
    y = np.where(mask, y, np.nan)
    yt = torch.as_tensor(np.nan_to_num(y, nan=0.0), device=device)
    ok = torch.as_tensor(np.isfinite(y), device=device)
    n = ok.sum(1, keepdim=True).clamp(min=1)
    mu = (yt * ok).sum(1, keepdim=True) / n
    sd = torch.sqrt((((yt - mu) * ok) ** 2).sum(1, keepdim=True) / n).clamp(min=1e-8)
    y_z = torch.where(ok, (yt - mu) / sd, torch.zeros_like(yt)).cpu().numpy().astype(np.float32)
    resid = np.nan_to_num(ds.resid[tickers].to_numpy(np.float32), nan=0.0)
    np.savez(f, dates=np.asarray(dates, dtype="datetime64[ns]"), tickers=np.asarray(tickers, dtype=str),
             names=np.asarray(names), source=np.asarray(source), mask=mask, y=y, y_z=y_z, resid=resid)
    return build_alpha_panel(use_cache=True)
