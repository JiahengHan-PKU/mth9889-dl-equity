"""Matrix VAE risk model: a variational autoencoder trained on historical correlation matrices (assignment,
covariance option B, literal form), added to the development risk study.

    vae_matrix   The input is a whole sample correlation matrix (trailing 252 daily returns of the day's universe,
                 names with at least 200 returns, Hao's ``week_input``). Each stock is a token whose features are its
                 coordinates on the top 16 sample eigenvectors scaled by the square root of the eigenvalue, so the
                 model is permutation-equivariant and handles a universe of varying size (up to 100 names). The
                 encoder is a two-layer Transformer over the stock tokens, mean-pooled into the mean and log-variance
                 of an 8-dimensional latent z. The decoder maps each stock's token embedding and z to a loading
                 b_i in R^8 and an idiosyncratic share, and reconstructs C_hat = B B' + diag(psi), rescaled to unit
                 diagonal. Training target: the realised correlation of the same names over the next 63 trading
                 days (a denoised version of the input). Loss: mean squared Frobenius error over valid pairs plus
                 1e-3 times the KL divergence. Prediction uses the posterior mean of z. Retrained each year on
                 sample dates (every 5 days from 2001) whose target window ended before the retrain date; 1500
                 AdamW steps, batches of 32 matrices, 2 seeds averaged. Covariance = 5 C_hat * outer(sd, sd).

Outputs: ``results/risk/vae/cov/vae_matrix.npz`` and ``results/risk/vae/risk_summary_all.csv`` (all estimators of
``results/risk/budget600/cov`` and ``results/risk/vae/cov`` evaluated together, as in ``run_risk_study.py``).

    python risk_matvae.py [--smoke]
"""
import argparse
import logging
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_risk_study as RS
from run_risk_study import RK

log = logging.getLogger("risk_matvae")
HOLD, KEIG, HOR, NMAX = RS.HOLD, 16, 63, 100


def tokens(inp):
    k = min(KEIG, len(inp.lam))
    t = np.zeros((len(inp.lam), KEIG), np.float32)
    t[:, :k] = inp.U[:, :k] * np.sqrt(inp.lam[:k])
    return t


class MatVAE(nn.Module):
    def __init__(self, d=64, z=8, K=8):
        super().__init__()
        self.inp = nn.Linear(KEIG, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.lat = nn.Linear(d, 2 * z)
        self.dec = nn.Sequential(nn.Linear(d + z, d), nn.GELU(), nn.Linear(d, K + 1))

    def forward(self, x, m, sample=True):
        h = self.enc(self.inp(x), src_key_padding_mask=~m)
        mf = m.float().unsqueeze(-1)
        mu, lv = self.lat((h * mf).sum(1) / mf.sum(1).clamp(min=1)).chunk(2, -1)
        lv = lv.clamp(-8, 4)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if sample else mu
        o = self.dec(torch.cat([h, z[:, None].expand(-1, h.shape[1], -1)], -1))
        B, psi = o[..., :-1], F.softplus(o[..., -1]) + 1e-3
        C = B @ B.transpose(1, 2) + torch.diag_embed(psi)
        s = torch.diagonal(C, dim1=1, dim2=2).clamp(min=1e-6).sqrt()
        C = C / (s[:, :, None] * s[:, None, :])
        kl = 0.5 * (lv.exp() + mu ** 2 - 1 - lv).sum(-1)
        return C, kl


def pad(samples):
    n = len(samples)
    X = np.zeros((n, NMAX, KEIG), np.float32)
    Y = np.zeros((n, NMAX, NMAX), np.float32)
    M = np.zeros((n, NMAX), bool)
    for i, (t, c) in enumerate(samples):
        k = len(t)
        X[i, :k], M[i, :k] = t, True
        if c is not None:
            Y[i, :k, :k] = c
    return X, Y, M


def fit_predict(train, pred, steps, seeds, device):
    X, Y, M = (torch.tensor(a, device=device) for a in pad(train))
    Xp, _, Mp = (torch.tensor(a, device=device) for a in pad([(t, None) for t in pred]))
    pair = (M[:, :, None] & M[:, None, :]).float()
    outs = []
    for s in seeds:
        torch.manual_seed(s)
        g = torch.Generator().manual_seed(s)
        net = MatVAE().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(0, len(X), (32,), generator=g).to(device)
            C, kl = net(X[i], M[i])
            rec = (((C - Y[i]) ** 2) * pair[i]).sum((1, 2)) / pair[i].sum((1, 2))
            loss = rec.mean() + 1e-3 * kl.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            outs.append(torch.cat([net(Xp[j:j + 64], Mp[j:j + 64], sample=False)[0]
                                   for j in range(0, len(Xp), 64)]).cpu().numpy())
        log.info("  seed %d last loss %.4f (rec %.4f)", s, loss.item(), rec.mean().item())
    return np.mean(outs, 0)


def build_samples(ret, uni, dates):
    """(date, target_end, tokens, realised correlation) every 5 days from 2001 with the target inside the panel."""
    out = []
    first = np.searchsorted(dates, np.datetime64("2001-01-02"))
    for p in range(max(first, RS.WINDOW), len(dates) - HOR - 1, HOLD):
        d = dates[p]
        inp = RK.week_input(ret, d, list(uni.columns[uni.loc[d].to_numpy()]), window=RS.WINDOW, min_obs=RS.MIN_OBS)
        if inp is None:
            continue
        Z, _ = RK.standardize(ret.iloc[p + 1:p + 1 + HOR][inp.cols].to_numpy())
        out.append((d, dates[p + HOR], tokens(inp), RK.sample_corr(Z).astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-only", action="store_true", help="skip fitting, evaluate the saved covariances now")
    ap.add_argument("--wait-min", type=int, default=0, help="minutes to wait for vae_spec.npz before evaluating")
    args = ap.parse_args()
    out = RS.JIAHENG_DIR / "results" / "risk" / ("vae_smoke" if args.smoke else "vae")
    (out / "cov").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(RS.JIAHENG_DIR / "logs" / "risk_matvae.log")])
    from joblib import Parallel, delayed
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(6 / 121)
    t0 = time.time()
    ds, ret, uni, sectors, dates, grid_all = RS.load_dev()
    grid = grid_all[::HOLD]
    starts = pd.Series(grid, index=grid).groupby(grid.year).first().tolist()
    if args.smoke:
        starts = starts[2:4]
        grid = grid[(grid >= starts[0]) & (grid < starts[1] + pd.Timedelta(days=365))][::4]
    tri = (1 + ret.fillna(0)).cumprod().where(ds.panel.prices["close"].loc[ret.index].notna())
    pos_of = {d: dates.get_loc(d) for d in grid}
    members = {d: list(uni.columns[uni.loc[d].to_numpy()]) for d in grid}

    def sl(d):
        p, m = pos_of[d], members[d]
        return ret.iloc[p - RS.WINDOW - 5:p + 1][m], tri.iloc[max(0, p - 53 * HOLD - 5):p + 1][m]
    cls = Parallel(n_jobs=8, batch_size=4)(delayed(RS.classical_covs)(*sl(d), len(sl(d)[1]) - 1, members[d])
                                           for d in grid)
    inputs = {d: c["inp"] for d, c in zip(grid, cls)}
    if args.eval_only:
        return evaluate(out, grid, ret, pos_of, sectors, args.wait_min, t0)
    samples = build_samples(ret, uni, dates)
    log.info("%d training matrices (%s..%s), last target end %s, %.0fs", len(samples), samples[0][0].date(),
             samples[-1][0].date(), samples[-1][1].date(), time.time() - t0)
    assert max(s[1] for s in samples) <= RS.DEV_END
    store, steps = {}, (30 if args.smoke else args.steps)
    for i, t_re in enumerate(starts):
        t1 = time.time()
        t_end = starts[i + 1] if i + 1 < len(starts) else grid[-1] + pd.Timedelta(days=1)
        train = [(s[2], s[3]) for s in samples if s[1] < t_re]
        assert all(s[1] < t_re for s in samples if s[1] < t_re)
        block = [d for d in grid if t_re <= d < t_end]
        if not block:
            continue
        C = fit_predict(train, [tokens(inputs[d]) for d in block], steps, (0, 1), device)
        for j, d in enumerate(block):
            inp = inputs[d]
            n = len(inp.lam)
            Cj = C[j, :n, :n].astype(np.float64)
            store[d] = (list(inp.cols), HOLD * Cj * np.outer(inp.sd, inp.sd))
        log.info("retrain %s: %d matrices, %d dates, %.0fs", t_re.date(), len(train), len(block), time.time() - t1)
    RS.save_covs(store, grid, out / "cov" / "vae_matrix.npz")
    log.info("vae_matrix fitted in %.1f min", (time.time() - t0) / 60)
    if args.smoke:
        return
    evaluate(out, grid, ret, pos_of, sectors, args.wait_min, t0)


def evaluate(out, grid, ret, pos_of, sectors, wait_min, t0):
    """All estimators of results/risk/budget600/cov and results/risk/vae/cov, evaluated together."""
    from joblib import Parallel, delayed
    spec = out / "cov" / "vae_spec.npz"
    for _ in range(wait_min):
        if spec.exists():
            break
        log.info("waiting for %s", spec)
        time.sleep(60)
    covs = {}
    names = RS.ESTIMATORS + ["vae_spec", "vae_factor", "vae_matrix"]
    for e in names:
        for root in ("budget600", "vae"):
            f = RS.JIAHENG_DIR / "results" / "risk" / root / "cov" / f"{e}.npz"
            if f.exists() and e not in covs:
                c = RS.load_covs(f)
                covs[e] = {d: (list(c[d].columns), c[d].to_numpy()) for d in grid if d in c}
    RS.ESTIMATORS = [e for e in names if e in covs]
    fut = {d: ret.iloc[pos_of[d] + RS.LAG + 1: pos_of[d] + RS.LAG + 1 + HOLD] for d in grid}
    res = Parallel(n_jobs=8, batch_size=2)(
        delayed(RS.evaluate_date)(d, {e: covs[e][d] for e in covs if d in covs[e]}, sectors, fut[d], i)
        for i, d in enumerate(grid))
    df = pd.DataFrame([r for rs, _ in res for r in rs])
    for e in covs:
        for tag in ("gmv", "ugmv"):
            prev, tv = None, {}
            for d, (_, W) in zip(grid, res):
                w = W[(e, tag)].fillna(0.0)
                tv[d] = np.nan if prev is None else float(w.sub(prev, fill_value=0).abs().sum())
                prev = w
            m = df.estimator == e
            df.loc[m, f"turnover_{tag}"] = df.loc[m, "date"].map(tv)
    df.to_parquet(out / "risk_study_all.parquet")
    summ = RS.summarise(df)
    summ.to_csv(out / "risk_summary_all.csv")
    cols = ["vol_gmv", "p_gmv_vs_nls", "p_gmv_vs_baseline", "vol_ugmv", "p_ugmv_vs_nls", "p_ugmv_vs_baseline",
            "turnover_gmv"]
    pd.set_option("display.width", 250)
    log.info("summary\n%s", summ[cols].round(4).to_string())
    log.info("done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
