"""Variational-autoencoder risk models (assignment, covariance option B), added to the development risk study.

Two estimators, both on the same dates, universe, windows and evaluation as ``run_risk_study.py``:

    vae_spec     conditional VAE (Sohn, Lee and Yan 2015) over the log-eigenvalue correction of the sample
                 correlation, with exactly the inputs, targets, training spectra and yearly retrains of Hao's Det and
                 Diffusion denoisers: encoder q(z | spectrum, correction), prior p(z | spectrum), decoder
                 p(correction | spectrum, z), each a small Transformer over eigenvalue tokens. The estimate is the
                 decoder mean averaged over 32 prior draws and 3 seeds, applied to the NLS eigenvalues.
    vae_factor   VAE latent factor model (nonlinear conditional autoencoder; Gu, Kelly and Xiu 2021; Duan et al.
                 2022): loadings beta = g(characteristics) with g a small MLP, factor returns f_t drawn from an
                 encoder of the day's characteristic-managed portfolios, Gaussian decoder r = beta f + e with a
                 variance per stock. Fit on each date's 252-day window with the same instruments as IPCA (whose
                 linear special case it is), K = 5. Covariance B Sigma_f B' + diag(residual variance).

The other estimators are read from ``results/risk/<tag>/cov`` and everything is re-evaluated together, so the
table in ``results/risk/vae/risk_summary.csv`` contains all of them.

    python risk_vae.py [--tag budget600] [--smoke]
"""
import argparse
import logging
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_risk_study as RS
from run_risk_study import RK

log = logging.getLogger("risk_vae")
HOLD = RS.HOLD


# ----------------------------------------------------------------------------------------------- conditional VAE
class Tokens(nn.Module):
    def __init__(self, d_in, d=64, heads=4, layers=2):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, x, m):
        return self.enc(self.inp(x), src_key_padding_mask=~m)


def pool(h, m):
    mf = m.float().unsqueeze(-1)
    return (h * mf).sum(1) / mf.sum(1).clamp(min=1)


class SpecCVAE(nn.Module):
    def __init__(self, z=8, d=64):
        super().__init__()
        self.q = Tokens(5, d)
        self.q_out = nn.Linear(d, 2 * z)
        self.p = Tokens(4, d)
        self.p_out = nn.Linear(d, 2 * z)
        self.dec = Tokens(4 + z, d)
        self.dec_out = nn.Linear(d, 1)

    def decode(self, x, m, z):
        h = self.dec(torch.cat([x, z[:, None, :].expand(-1, x.shape[1], -1)], -1), m)
        return self.dec_out(h).squeeze(-1)

    def prior(self, x, m):
        mu, lv = self.p_out(pool(self.p(x, m), m)).chunk(2, -1)
        return mu, lv.clamp(-8, 4)

    def loss(self, x, y, m):
        mq, lq = self.q_out(pool(self.q(torch.cat([x, y[..., None]], -1), m), m)).chunk(2, -1)
        lq = lq.clamp(-8, 4)
        mp, lp = self.prior(x, m)
        z = mq + torch.randn_like(mq) * (0.5 * lq).exp()
        rec = (0.5 * (self.decode(x, m, z) - y) ** 2 * m).sum(1)
        kl = 0.5 * (lp - lq + (lq.exp() + (mq - mp) ** 2) / lp.exp() - 1).sum(-1)
        return (rec + kl).mean() / m.float().sum(1).mean(), (kl.mean()).item()

    @torch.no_grad()
    def predict(self, x, m, draws=32):
        mp, lp = self.prior(x, m)
        out = 0
        for _ in range(draws):
            out = out + self.decode(x, m, mp + torch.randn_like(mp) * (0.5 * lp).exp())
        return out / draws


def fit_cvae(X, Y, M, steps, seeds, device, batch=256, lr=1e-3):
    sc = float(Y[M].std())
    Xt, Yt, Mt = (torch.tensor(a, device=device) for a in (X, Y / sc, M))
    nets, kls = [], []
    for s in seeds:
        torch.manual_seed(s)
        g = torch.Generator().manual_seed(s)
        net = SpecCVAE().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for it in range(steps):
            i = torch.randint(0, len(Xt), (batch,), generator=g).to(device)
            loss, kl = net.loss(Xt[i], Yt[i], Mt[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        nets.append(net.eval())
        kls.append(kl)

    def predict(Xp, Mp):
        x, m = torch.tensor(Xp, device=device), torch.tensor(Mp, device=device)
        torch.manual_seed(1000)
        return (torch.stack([n.predict(x, m) for n in nets]).mean(0) * sc).cpu().numpy()
    return predict, float(np.mean(kls))


def cvae_one(X, Y, M, Xb, Mb, steps, seed):
    """One seed of the conditional VAE on CPU (one thread); returns the correction on ``Xb`` and the last KL."""
    torch.set_num_threads(2)
    predict, kl = fit_cvae(X, Y, M, steps, (seed,), "cpu")
    return predict(Xb, Mb), kl


def vae_spec_corrections(ret, grid, inputs, device, steps, seeds):
    """Yearly retrains as in run_risk_study.py; every (year, seed) fit runs in its own CPU process."""
    from joblib import Parallel, delayed
    with open(RS.JIAHENG_DIR / "results" / "risk" / "cache" / "spec_samples.pkl", "rb") as fh:
        samples = pickle.load(fh)
    assert max(s.target_end for s in samples) <= RS.DEV_END
    starts = pd.Series(grid, index=grid).groupby(grid.year).first().tolist()
    t0 = time.time()
    years = []
    for i, t_re in enumerate(starts):
        t_end = starts[i + 1] if i + 1 < len(starts) else grid[-1] + pd.Timedelta(days=1)
        train = [s for s in samples if s.target_end < t_re]
        block = [d for d in grid if t_re <= d < t_end]
        Xb, _, Mb = RK.stack([RK.SpecSample(RK.spectrum_feats(inputs[d].lam, inputs[d].d_nls, RS.WINDOW),
                                            np.zeros(len(inputs[d].lam), np.float32), d) for d in block])
        years.append((t_re, len(train), block, RK.stack(train), Xb, Mb))
    jobs = [(k, s) for k in range(len(years)) for s in seeds]
    out = Parallel(n_jobs=min(10, len(jobs)), batch_size=1)(
        delayed(cvae_one)(*years[k][3], years[k][4], years[k][5], steps, s) for k, s in jobs)
    preds, rows = {}, []
    for k, (t_re, n_train, block, _, _, _) in enumerate(years):
        res = [o for (kk, _), o in zip(jobs, out) if kk == k]
        r = np.mean([o[0] for o in res], 0)
        for j, d in enumerate(block):
            preds[d] = r[j, :len(inputs[d].lam)].astype(np.float64)
        rows.append({"retrain": t_re.date(), "train_spectra": n_train, "kl_last": float(np.mean([o[1] for o in res]))})
    log.info("vae_spec: %d yearly fits x %d seeds in %.0fs (CPU)", len(years), len(seeds), time.time() - t0)
    return preds, pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- VAE factor model
class FactorVAE(nn.Module):
    def __init__(self, L, N, K=5, h=16):
        super().__init__()
        self.beta = nn.Sequential(nn.Linear(L, h), nn.GELU(), nn.Linear(h, K))
        self.enc = nn.Sequential(nn.Linear(L, h), nn.GELU(), nn.Linear(h, 2 * K))
        self.log_s = nn.Parameter(torch.zeros(N))


def vae_factor_cov(R, Z, Z_now, K=5, steps=400, seed=0, device="cuda", min_obs=60):
    """Daily covariance [N, N] from a VAE factor model fit on one window (R [T, N] with NaN, Z [T, N, L])."""
    torch.manual_seed(seed)
    s0 = float(np.nanstd(R))
    m = torch.tensor(np.isfinite(R), device=device)
    r = torch.tensor(np.nan_to_num(R / s0), dtype=torch.float32, device=device)
    z = torch.tensor(Z, dtype=torch.float32, device=device)
    T, N, L = Z.shape
    net = FactorVAE(L, N, K).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    mf = m.float()
    port = torch.einsum("tnl,tn->tl", z, r * mf) / mf.sum(1, keepdim=True).clamp(min=1)    # managed portfolios
    for _ in range(steps):
        mu, lv = net.enc(port).chunk(2, -1)
        lv = lv.clamp(-8, 4)
        f = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        b = net.beta(z)                                                                     # [T, N, K]
        e = r - (b * f[:, None, :]).sum(-1)
        nll = 0.5 * (2 * net.log_s + e ** 2 * torch.exp(-2 * net.log_s))
        kl = 0.5 * (lv.exp() + mu ** 2 - 1 - lv).sum(-1)
        loss = ((nll * mf).sum() + kl.sum()) / mf.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        mu, _ = net.enc(port).chunk(2, -1)
        b = net.beta(z)
        E = torch.where(m, r - (b * mu[:, None, :]).sum(-1), torch.full_like(r, float("nan"))).cpu().numpy()
        Fm = mu.cpu().numpy().astype(np.float64)
        B = net.beta(torch.tensor(Z_now, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
    Sf = np.cov(Fm, rowvar=False, ddof=1).reshape(K, K)
    s2 = np.nanvar(E, 0, ddof=1)
    nobs = np.isfinite(E).sum(0)
    s2 = np.where((nobs >= min_obs) & np.isfinite(s2), s2, np.nanmedian(s2))
    return (B @ Sf @ B.T + np.diag(s2)) * s0 ** 2


def factor_cpu(R, Z, Z_now, steps, seed):
    torch.set_num_threads(1)
    return vae_factor_cov(R, Z, Z_now, steps=steps, seed=seed, device="cpu")


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="budget600", help="read the other estimators from results/risk/<tag>/cov")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3, help="Dec 20: 1 seed and 600 steps to meet the deadline")
    args = ap.parse_args()
    out = RS.JIAHENG_DIR / "results" / "risk" / ("vae_smoke" if args.smoke else "vae")
    (out / "cov").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(RS.JIAHENG_DIR / "logs" / "risk_vae.log")])
    from joblib import Parallel, delayed
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(8 / 121)
    t0 = time.time()
    ds, ret, uni, sectors, dates, grid_all = RS.load_dev()
    grid = grid_all[::HOLD]
    if args.smoke:
        grid = grid[grid.year.isin([2008, 2014])][::4]
    tri = (1 + ret.fillna(0)).cumprod().where(ds.panel.prices["close"].loc[ret.index].notna())
    pos_of = {d: dates.get_loc(d) for d in grid}
    members = {d: list(uni.columns[uni.loc[d].to_numpy()]) for d in grid}

    def sl(d):
        p, m = pos_of[d], members[d]
        return ret.iloc[p - RS.WINDOW - 5:p + 1][m], tri.iloc[max(0, p - 53 * HOLD - 5):p + 1][m]
    cls = Parallel(n_jobs=8, batch_size=4)(delayed(RS.classical_covs)(*sl(d), len(sl(d)[1]) - 1, members[d])
                                           for d in grid)
    inputs = {d: c["inp"] for d, c in zip(grid, cls)}
    new = {"vae_factor": {}, "vae_spec": {}}

    # VAE factor model, one fit per date (saved at once; reused if present)
    t1 = time.time()
    fpath = out / "cov" / "vae_factor.npz"
    chars = RS.ipca_characteristics(ds, ret)
    sec_codes, sec_names = pd.factorize(pd.Series(sectors).reindex(ret.columns).fillna("Unknown"))
    col = {c: j for j, c in enumerate(ret.columns)}
    if fpath.exists():
        c = RS.load_covs(fpath)
        new["vae_factor"] = {d: (list(c[d].columns), c[d].to_numpy()) for d in grid}
    def factor_jobs():
        for k, d in enumerate(grid):
            inp = inputs[d]
            j = np.array([col[c] for c in inp.cols])
            p = pos_of[d]
            days = np.arange(p - len(inp.R) + 1, p + 1)
            Z = np.stack([RK.instruments(chars[:, q - 1][:, j].T, sec_codes[j], len(sec_names)) for q in days])
            Z_now = RK.instruments(chars[:, p][:, j].T, sec_codes[j], len(sec_names))
            yield inp.R, Z, Z_now, (60 if args.smoke else 400), k
    if not fpath.exists():
        covs_f = Parallel(n_jobs=18, batch_size=1)(delayed(factor_cpu)(*a) for a in factor_jobs())
        new["vae_factor"] = {d: (list(inputs[d].cols), HOLD * S) for d, S in zip(grid, covs_f)}
        log.info("vae_factor %d dates in %.0fs (CPU, 18 processes)", len(grid), time.time() - t1)

    if not fpath.exists():
        RS.save_covs(new["vae_factor"], grid, fpath)
    # conditional VAE spectral denoiser, yearly retrains
    preds, fit_log = vae_spec_corrections(ret, grid, inputs, device, 30 if args.smoke else args.steps,
                                          (0,) if args.smoke else tuple(range(args.seeds)))
    fit_log.to_csv(out / "vae_spec_fit_log.csv", index=False)
    for d in grid:
        inp = inputs[d]
        C = RK.rebuild_corr(inp.U, inp.d_nls * np.exp(preds[d]))
        new["vae_spec"][d] = (list(inp.cols), HOLD * C * np.outer(inp.sd, inp.sd))
    for e, store in new.items():
        RS.save_covs(store, grid, out / "cov" / f"{e}.npz")

    # evaluate together with the saved estimators
    covs = {}
    for e in RS.ESTIMATORS:
        f = RS.JIAHENG_DIR / "results" / "risk" / args.tag / "cov" / f"{e}.npz"
        if f.exists():
            c = RS.load_covs(f)
            covs[e] = {d: (list(c[d].columns), c[d].to_numpy()) for d in grid if d in c}
    covs.update(new)
    RS.ESTIMATORS = RS.ESTIMATORS + ["vae_spec", "vae_factor"]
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
    df.to_parquet(out / "risk_study.parquet")
    summ = RS.summarise(df)
    summ.to_csv(out / "risk_summary.csv")
    cols = ["vol_gmv", "bias_gmv_mean", "p_gmv_vs_nls", "p_gmv_vs_lw", "p_gmv_vs_baseline", "vol_ugmv",
            "p_ugmv_vs_nls", "p_ugmv_vs_lw", "p_ugmv_vs_baseline", "turnover_gmv"]
    pd.set_option("display.width", 250)
    log.info("summary\n%s", summ[[c for c in cols if c in summ]].round(4).to_string())
    log.info("done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
