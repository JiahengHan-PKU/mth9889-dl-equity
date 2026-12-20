"""Small cross-sectional alpha networks. Every model maps one batch of days to one score per stock and day.

Inputs of ``forward``:
    x:     [B, N, F]       today's features (rank-gauss)
    seq:   [B, N, L, C]    the last L days of each stock's sequence channels (optional)
    mask:  [B, N]          stocks in the universe
Output: [B, N] scores, standardised within each day over the masked stocks (CSNorm), plus optional auxiliary
heads in a dict.

Encoders share one design: a per-stock embedding h [B, N, H] built from today's features and/or the sequence,
then an optional relation block (stocks exchange information within a day), then the head. All weights are
shared across stocks, so names entering and leaving the universe need no special handling.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def cs_norm(s: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standardise scores within each day over the masked stocks."""
    m = mask.float()
    n = m.sum(-1, keepdim=True).clamp(min=1)
    mu = (s * m).sum(-1, keepdim=True) / n
    sd = torch.sqrt((((s - mu) * m) ** 2).sum(-1, keepdim=True) / n + eps)
    return (s - mu) / sd * m


@dataclass
class NetConfig:
    """Architecture switches and sizes. ``encoder``: mlp, lstm, gru, tcn, cnn_tf, tf, gru_ode."""
    encoder: str = "mlp"
    n_features: int = 21
    seq_channels: int = 0
    seq_len: int = 30
    hidden: int = 64
    layers: int = 1
    dropout: float = 0.1
    heads: int = 4
    use_features: bool = True             # sequence encoders: also feed today's features through an MLP branch
    relation: str = "none"                # none, gat (graph), gcn (graph convolution), csattn (all stocks of the day)
    aux_vol: bool = False                 # extra head predicting 5-day realised volatility
    ode_steps: int = 4
    fvae: bool = False                    # FactorVAE head (Duan et al. 2022) instead of the linear score head
    fvae_factors: int = 8
    fvae_portfolios: int = 32
    feat_attn: bool = False               # feature branch as an FT-Transformer layer (one token per feature)


class FeatureMLP(nn.Module):
    def __init__(self, f_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        mods, d = [], f_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class FeatureAttention(nn.Module):
    """Feature tokens (Gorishniy et al. 2021, FT-Transformer): token_j = x_j w_j + b_j, a CLS token, one pre-LN
    attention block over the tokens, the CLS output mapped to ``hidden``. The CLS-to-feature attention of the last
    forward pass (averaged over heads) is kept in ``last_attn`` [..., F] for importance analysis."""
    def __init__(self, f_in: int, hidden: int, dropout: float, d: int = 16, heads: int = 2):
        super().__init__()
        self.w = nn.Parameter(torch.randn(f_in, d) / math.sqrt(d))
        self.b = nn.Parameter(torch.zeros(f_in, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.out = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
        self.last_attn = None

    def forward(self, x):                              # x [B, N, F]
        B, N, Fn = x.shape
        t = x.reshape(B * N, Fn, 1) * self.w + self.b
        t = torch.cat([self.cls.expand(B * N, -1, -1), t], 1)
        h = self.ln1(t)
        a, w = self.att(h, h, h, need_weights=True, average_attn_weights=True)
        t = t + a
        t = t + self.ff(self.ln2(t))
        self.last_attn = w[:, 0, 1:].detach().view(B, N, Fn)
        return self.out(t[:, 0]).view(B, N, -1)


class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, dilation):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)

    def forward(self, x):                              # x [M, C, L]
        return self.conv(F.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    """Dilated causal convolutions with residual blocks (Bai, Kolter and Koltun 2018); reads the last step."""
    def __init__(self, c_in, hidden, layers, dropout, k=3):
        super().__init__()
        self.inp = nn.Conv1d(c_in, hidden, 1)
        self.blocks = nn.ModuleList()
        for i in range(max(layers, 1) * 2):
            self.blocks.append(nn.ModuleList([CausalConv(hidden, hidden, k, 2 ** i), nn.Dropout(dropout)]))

    def forward(self, x):                              # x [M, L, C]
        h = self.inp(x.transpose(1, 2))
        for conv, drop in self.blocks:
            h = h + drop(F.gelu(conv(h)))
        return h[:, :, -1]


class CNNTransformer(nn.Module):
    """Guijarro-Ordonez, Pelger and Zanotti (2022): causal convolutions for local patterns, then one attention
    layer over time, no positional encoding, read out at the last time step."""
    def __init__(self, c_in, hidden, heads, dropout, filters=8):
        super().__init__()
        self.c1 = CausalConv(c_in, filters, 2, 1)
        self.c2 = CausalConv(filters, filters, 2, 1)
        self.norm = nn.InstanceNorm1d(filters, affine=True)
        self.tf = nn.TransformerEncoderLayer(filters, heads, 2 * filters, dropout, batch_first=True,
                                             norm_first=True)
        self.out = nn.Linear(filters, hidden)

    def forward(self, x):                              # x [M, L, C]
        z = x.transpose(1, 2)
        h = F.relu(self.c1(z))
        h = self.norm(F.relu(self.c2(h)) + h)
        h = self.tf(h.transpose(1, 2))
        return self.out(h[:, -1])


class TemporalTransformer(nn.Module):
    """Patch embedding of the sequence (PatchTST-style, patches of 5 days), learned positions, pre-LN encoder."""
    def __init__(self, c_in, seq_len, hidden, layers, heads, dropout, patch=5):
        super().__init__()
        self.patch = patch
        n_p = seq_len // patch
        self.emb = nn.Linear(c_in * patch, hidden)
        self.pos = nn.Parameter(torch.zeros(1, n_p, hidden))
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, max(layers, 1))

    def forward(self, x):                              # x [M, L, C]
        M, L, C = x.shape
        n_p = L // self.patch
        z = x[:, L - n_p * self.patch:].reshape(M, n_p, self.patch * C)
        h = self.enc(self.emb(z) + self.pos)
        return h[:, -1]


class GRUODE(nn.Module):
    """GRU-ODE (De Brouwer et al. 2019): between observations the hidden state follows dh/dt = (1 - z)(g - h),
    integrated with ``steps`` Euler steps per day; each observation updates h with a GRU cell."""
    def __init__(self, c_in, hidden, steps):
        super().__init__()
        self.cell = nn.GRUCell(c_in, hidden)
        self.z = nn.Linear(hidden, hidden)
        self.g = nn.Linear(hidden, hidden)
        self.steps = steps

    def forward(self, x):                              # x [M, L, C]
        h = x.new_zeros(x.shape[0], self.cell.hidden_size)
        dt = 1.0 / self.steps
        for t in range(x.shape[1]):
            for _ in range(self.steps):
                z = torch.sigmoid(self.z(h))
                g = torch.tanh(self.g(h))
                h = h + dt * (1 - z) * (g - h)
            h = self.cell(x[:, t], h)
        return h


class GatedGAT(nn.Module):
    """One graph-attention layer over a given adjacency with separate self and neighbour weights, added through a
    gate initialised at zero (so the block starts as the identity), with DropEdge during training."""
    def __init__(self, hidden, heads, dropout, drop_edge=0.2):
        super().__init__()
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.heads = heads
        self.gate = nn.Parameter(torch.zeros(1))
        self.drop_edge = drop_edge
        self.drop = nn.Dropout(dropout)

    def forward(self, h, adj):                         # h [B, N, H], adj [B, N, N] bool
        B, N, H = h.shape
        d = H // self.heads
        q = self.q(h).view(B, N, self.heads, d).transpose(1, 2)
        k = self.k(h).view(B, N, self.heads, d).transpose(1, 2)
        v = self.v(h).view(B, N, self.heads, d).transpose(1, 2)
        a = adj
        if self.training and self.drop_edge > 0:
            a = a & (torch.rand_like(a, dtype=torch.float) > self.drop_edge)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d)
        att = att.masked_fill(~a[:, None], float("-inf"))
        att = torch.nan_to_num(torch.softmax(att, -1))
        msg = (self.drop(att) @ v).transpose(1, 2).reshape(B, N, H)
        return h + torch.tanh(self.gate) * msg


class GatedGCN(nn.Module):
    """One graph-convolution layer (Kipf and Welling 2017): symmetric-normalised adjacency with self loops times a
    linear map of the embeddings, added through a gate initialised at zero, with DropEdge during training."""
    def __init__(self, hidden, dropout, drop_edge=0.2):
        super().__init__()
        self.lin = nn.Linear(hidden, hidden)
        self.gate = nn.Parameter(torch.zeros(1))
        self.drop_edge = drop_edge
        self.drop = nn.Dropout(dropout)

    def forward(self, h, adj):                         # h [B, N, H], adj [B, N, N] bool
        a = adj
        if self.training and self.drop_edge > 0:
            a = a & (torch.rand_like(a, dtype=torch.float) > self.drop_edge)
        a = a.float() + torch.eye(a.shape[-1], device=a.device)[None]
        d = a.sum(-1).rsqrt()
        a = d[:, :, None] * a * d[:, None, :]
        msg = F.gelu(a @ self.lin(h))
        return h + torch.tanh(self.gate) * self.drop(msg)


class FactorVAEHead(nn.Module):
    """FactorVAE (Duan, Wang, Zhou, Li, Zhang and Wang 2022) on top of the stock embeddings.

    Posterior (training only): ``P`` softmax portfolios of today's stocks turn the realised labels into ``K``
    factor returns. Prior: ``K`` attention heads over the embeddings predict the same factors from features only.
    Decoder: y_i = alpha_i + beta_i' z with idiosyncratic noise. The loss is the Gaussian negative log-likelihood
    under the posterior plus the KL divergence of posterior from prior. Scores use the prior mean only.
    """
    def __init__(self, hidden, K, P):
        super().__init__()
        self.port = nn.Linear(hidden, P)
        self.post = nn.Linear(P, 2 * K)
        self.alpha = nn.Sequential(nn.Linear(hidden, hidden), nn.LeakyReLU(), nn.Linear(hidden, 2))
        self.beta = nn.Linear(hidden, K)
        self.query = nn.Parameter(torch.randn(K, hidden) / math.sqrt(hidden))
        self.key = nn.Linear(hidden, hidden)
        self.val = nn.Linear(hidden, hidden)
        self.prior = nn.Sequential(nn.Linear(hidden, hidden), nn.LeakyReLU(), nn.Linear(hidden, 2))

    def _decode(self, h, mu_z, sd_z):
        a = self.alpha(h)
        mu_a, sd_a = a[..., 0], F.softplus(a[..., 1]) + 1e-4
        b = self.beta(h)                                        # [B, N, K]
        mu = mu_a + (b * mu_z[:, None, :]).sum(-1)
        var = sd_a ** 2 + ((b ** 2) * (sd_z[:, None, :] ** 2)).sum(-1)
        return mu, var

    def forward(self, h, mask, y=None, hy=None):
        neg = -1e4
        k = self.key(h)
        att = (self.query[None] @ k.transpose(1, 2)) / math.sqrt(h.shape[-1])      # [B, K, N]
        att = torch.softmax(att.masked_fill(~mask[:, None, :], neg), -1)
        pr = self.prior(att @ self.val(h))                                          # [B, K, 2]
        mu_p, sd_p = pr[..., 0], F.softplus(pr[..., 1]) + 1e-4
        out = {"score": self._decode(h, mu_p, sd_p)[0]}
        if y is not None:
            w = torch.softmax(self.port(h).masked_fill(~hy[..., None], neg), 1)    # [B, N, P]
            yp = (w * torch.where(hy, y, torch.zeros_like(y))[..., None]).sum(1)    # [B, P]
            q = self.post(yp).view(y.shape[0], -1, 2)
            mu_q, sd_q = q[..., 0], F.softplus(q[..., 1]) + 1e-4
            mu, var = self._decode(h, mu_q, sd_q)
            nll = 0.5 * (torch.log(var) + (y - mu) ** 2 / var)
            nll = (nll * hy).sum() / hy.sum().clamp(min=1)
            kl = (torch.log(sd_p / sd_q) + (sd_q ** 2 + (mu_q - mu_p) ** 2) / (2 * sd_p ** 2) - 0.5).sum(-1).mean()
            out["vae_loss"] = nll + kl
        return out


class AlphaNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        H, enc = cfg.hidden, cfg.encoder
        d = 0
        if enc == "mlp" or cfg.use_features:
            self.feat = (FeatureAttention(cfg.n_features, H, cfg.dropout) if cfg.feat_attn else
                         FeatureMLP(cfg.n_features, H, max(cfg.layers, 1), cfg.dropout))
            d += H
        if enc != "mlp":
            C = cfg.seq_channels
            if enc == "lstm":
                self.seq = nn.LSTM(C, H, num_layers=max(cfg.layers, 1), batch_first=True,
                                   dropout=cfg.dropout if cfg.layers > 1 else 0.0)
            elif enc == "gru":
                self.seq = nn.GRU(C, H, num_layers=max(cfg.layers, 1), batch_first=True,
                                  dropout=cfg.dropout if cfg.layers > 1 else 0.0)
            elif enc == "tcn":
                self.seq = TCN(C, H, cfg.layers, cfg.dropout)
            elif enc == "cnn_tf":
                self.seq = CNNTransformer(C, H, cfg.heads, cfg.dropout)
            elif enc == "tf":
                self.seq = TemporalTransformer(C, cfg.seq_len, H, cfg.layers, cfg.heads, cfg.dropout)
            elif enc == "gru_ode":
                self.seq = GRUODE(C, H, cfg.ode_steps)
            else:
                raise ValueError(enc)
            d += H
        self.fuse = nn.Sequential(nn.Linear(d, H), nn.GELU(), nn.Dropout(cfg.dropout))
        self.rel = GatedGAT(H, cfg.heads, cfg.dropout) if cfg.relation in ("gat", "csattn") else None
        if cfg.relation == "gcn":
            self.rel = GatedGCN(H, cfg.dropout)
        self.head = nn.Linear(H, 1)
        self.fvae = FactorVAEHead(H, cfg.fvae_factors, cfg.fvae_portfolios) if cfg.fvae else None
        self.vol_head = nn.Linear(H, 1) if cfg.aux_vol else None

    def embed(self, x, seq, mask):
        B, N = mask.shape
        parts = []
        if hasattr(self, "feat"):
            parts.append(self.feat(x))
        if hasattr(self, "seq"):
            s = seq.reshape(B * N, seq.shape[2], seq.shape[3])
            if isinstance(self.seq, (nn.LSTM, nn.GRU)):
                out, _ = self.seq(s)
                z = out[:, -1]
            else:
                z = self.seq(s)
            parts.append(z.view(B, N, -1))
        return self.fuse(torch.cat(parts, -1))

    def forward(self, x, seq, mask, adj=None, y=None, hy=None) -> Dict[str, torch.Tensor]:
        h = self.embed(x, seq, mask)
        if self.fvae is not None:
            o = self.fvae(h.float(), mask, y, hy)
            o["score"] = cs_norm(o["score"], mask)
            return o
        if self.rel is not None:
            full = mask[:, None, :] & mask[:, :, None]
            h = self.rel(h, full if self.cfg.relation == "csattn" else adj & full)
        out = {"score": cs_norm(self.head(h).squeeze(-1), mask)}
        if self.vol_head is not None:
            out["vol"] = self.vol_head(h).squeeze(-1)
        return out


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
