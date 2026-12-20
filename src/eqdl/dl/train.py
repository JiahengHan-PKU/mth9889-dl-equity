"""Training and prediction of one deep alpha model, and the losses.

One call of ``fit_predict`` trains one seed on a set of training days and returns scores on the prediction days,
plus the validation IC after every epoch when validation days are given. The walk-forward drivers call it once per
(fold, seed) in parallel processes.
"""
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from eqdl.alpha.walkforward import LABEL_END
from eqdl.dl.data import DayData
from eqdl.dl.models import AlphaNet, NetConfig, n_params


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 10
    batch_days: int = 32
    loss: str = "ic"                 # ic, mse, wpcc
    aux_weight: float = 0.0          # weight of the volatility head loss
    grad_clip: float = 1.0


def ic_loss(s, y, m):
    """Minus the mean over days of the Pearson correlation between score and label among valid stocks."""
    mf = m.float()
    n = mf.sum(-1).clamp(min=2)
    sc = (s - (s * mf).sum(-1, keepdim=True) / n[:, None]) * mf
    yc = (y - (y * mf).sum(-1, keepdim=True) / n[:, None]) * mf
    c = (sc * yc).sum(-1) / torch.sqrt((sc ** 2).sum(-1) * (yc ** 2).sum(-1)).clamp(min=1e-8)
    return -c.mean()


def wpcc_loss(s, y, m):
    """Weighted Pearson correlation with weights 0.5^(rank / (n - 1)) by descending score (no gradient)."""
    mf = m.float()
    with torch.no_grad():
        r = torch.where(m, s, torch.full_like(s, -1e9)).argsort(-1, descending=True).argsort(-1).float()
        n = mf.sum(-1, keepdim=True).clamp(min=2)
        w = torch.pow(0.5, r / (n - 1)) * mf
        w = w / w.sum(-1, keepdim=True)
    ms, my = (w * s).sum(-1, keepdim=True), (w * y).sum(-1, keepdim=True)
    cov = (w * (s - ms) * (y - my)).sum(-1)
    vs, vy = (w * (s - ms) ** 2).sum(-1), (w * (y - my) ** 2).sum(-1)
    return -(cov / torch.sqrt(vs * vy).clamp(min=1e-8)).mean()


def mse_loss(s, y, m):
    mf = m.float()
    return (((s - y) ** 2) * mf).sum() / mf.sum().clamp(min=1)


LOSSES = {"ic": ic_loss, "wpcc": wpcc_loss, "mse": mse_loss}


def _scores(model, data: DayData, days: torch.Tensor, seq_len: int, chunk: int = 64) -> torch.Tensor:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(days), chunk):
            d = days[i:i + chunk]
            x, seq, m, _, _, _, adj = data.batch(d, seq_len)
            out.append(model(x, seq, m, adj)["score"].float())
    return torch.cat(out)


def _rank_ic_days(s, data: DayData, days) -> torch.Tensor:
    from eqdl.alpha.walkforward import rank_ic
    idx, m = data.idx[days], data.valid[days]
    dd = days[:, None].expand_as(idx)
    y = torch.where(data.has_y[dd, idx], data.y_z[dd, idx], torch.full_like(s, float("nan")))
    return rank_ic(s, y, m)


def fit_predict(data: DayData, ncfg: NetConfig, tcfg: TrainConfig, train_days: np.ndarray,
                pred_days: Optional[np.ndarray] = None, val_days: Optional[np.ndarray] = None,
                seed: int = 0) -> Dict:
    """Train one model. Returns ``{'scores': [len(pred_days), 100] or None, 'val_ic': [epochs, len(val_days)]
    or None, 'n_params': int}``. Scores are aligned with ``data.idx`` of each prediction day."""
    if pred_days is not None:
        assert train_days.max() + LABEL_END < pred_days.min(), "training label not known at the first prediction"
    if val_days is not None:
        assert train_days.max() + LABEL_END < val_days.min(), "training label overlaps validation"
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = data.X.device
    model = AlphaNet(ncfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay, betas=(0.9, 0.98))
    loss_fn = LOSSES[tcfg.loss]
    seq_len = ncfg.seq_len if ncfg.encoder != "mlp" else 0
    tr = torch.as_tensor(train_days, device=dev)
    # keep only days with a usable cross-section (early days of an expanding window have no universe yet)
    n_lab = (data.has_y[tr[:, None], data.idx[tr]] & data.valid[tr]).sum(1)
    tr = tr[n_lab >= 20]
    steps = max(1, len(tr) // tcfg.batch_days)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg.lr, total_steps=steps * tcfg.epochs,
                                                pct_start=0.1)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    val_curve = []
    vd = torch.as_tensor(val_days, device=dev) if val_days is not None else None
    for ep in range(tcfg.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev, generator=g)]
        for b in range(steps):
            d = perm[b * tcfg.batch_days:(b + 1) * tcfg.batch_days]
            x, seq, m, y, hy, v, adj = data.batch(d, seq_len)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if ncfg.fvae:
                    out = model(x, seq, m, adj, y=y, hy=hy)
                    loss = out["vae_loss"]
                else:
                    out = model(x, seq, m, adj)
                    loss = loss_fn(out["score"].float(), y, hy)
                if tcfg.aux_weight > 0 and "vol" in out:
                    loss = loss + tcfg.aux_weight * mse_loss(out["vol"].float(), v, hy & (v != 0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            sched.step()
        if vd is not None:
            val_curve.append(_rank_ic_days(_scores(model, data, vd, seq_len), data, vd).cpu().numpy())
    res = {"val_ic": np.array(val_curve) if val_curve else None, "n_params": n_params(model), "scores": None}
    if pred_days is not None:
        pdays = torch.as_tensor(pred_days, device=dev)
        res["scores"] = _scores(model, data, pdays, seq_len).cpu().numpy()
    return res
