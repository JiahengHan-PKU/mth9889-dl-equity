"""Simulation: how much data does a neural network need to beat ridge at a stock-return signal-to-noise ratio?

Synthetic panels with 100 stocks a day and 40 standard normal features. The true score is
    s = sqrt(1 - rho) * linear(X) + sqrt(rho) * nonlinear(X),
where linear is a random projection and nonlinear a random two-layer ReLU teacher (32 units) with its linear part
regressed out, both scaled to unit variance. The label is y = s + noise, with the noise set so that the oracle
(s itself) has a daily Pearson IC of ``--oracle-ic`` (default 0.05, a little above the best real model).
Models: ridge, random-feature ridge (4096 features) and MLPs of width 64 and 512, each trained on
2 to 64 years of daily cross-sections (252 days), penalty or early stopping chosen on the last 20% of the
training days, then scored by mean daily rank IC on 10 fresh years. Output: ``results/diagnostics/sim_capacity_rep{r}.csv`` (one file per repetition, run in parallel).

    python sim_capacity.py
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
import torch

from eqdl.paths import JIAHENG_DIR

N, F, DAYS = 100, 40, 252
DEV = "cuda"


def teacher(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    b = torch.randn(F, device=DEV, generator=g)
    W1 = torch.randn(F, 32, device=DEV, generator=g) / np.sqrt(F)
    w2 = torch.randn(32, device=DEV, generator=g)
    # calibrate on a large sample: unit variance for both parts, nonlinear part orthogonal to the linear span of X
    Xc = draw_X(2000, g).reshape(-1, F)                    # same feature distribution as the panels
    lin_c = Xc @ b
    nl_c = torch.relu(Xc @ W1) @ w2
    beta = torch.linalg.lstsq(Xc, nl_c[:, None]).solution[:, 0]
    nl_c = nl_c - Xc @ beta
    return dict(b=b / lin_c.std(), W1=W1, w2=w2, beta=beta, nl_mu=nl_c.mean(), nl_sd=nl_c.std())


def signal(X, t, rho):
    lin = X @ t["b"]
    nl = ((torch.relu(X @ t["W1"]) @ t["w2"]) - X @ t["beta"] - t["nl_mu"]) / t["nl_sd"]
    return np.sqrt(1 - rho) * lin + np.sqrt(rho) * nl


NOISE_DF = 0.0      # Student-t degrees of freedom of the label noise (0 = Gaussian), set from --noise-df
FEAT_CORR = 0.0     # within-group feature correlation (8 groups of 5 features), set from --feat-corr


def draw_X(n_days, g):
    Z = torch.randn(n_days, N, F, device=DEV, generator=g)
    if FEAT_CORR <= 0:
        return Z
    common = torch.randn(n_days, N, 8, device=DEV, generator=g).repeat_interleave(F // 8, dim=2)
    return np.sqrt(FEAT_CORR) * common + np.sqrt(1 - FEAT_CORR) * Z


def true_score(X, t, rho, day0=0, t2=None, omega=0.0):
    if t2 is None or omega == 0.0:
        return signal(X, t, rho)
    d = torch.arange(day0, day0 + X.shape[0], device=DEV, dtype=torch.float32)[:, None]
    return torch.cos(omega * d) * signal(X, t, rho) + torch.sin(omega * d) * signal(X, t2, rho)


def make(n_days, t, rho, noise_sd, g, day0=0, t2=None, omega=0.0):
    """Panel of n_days days starting at calendar day day0. With a second teacher t2 the truth drifts:
    s_d = cos(omega d) s1 + sin(omega d) s2, so truths k days apart have correlation cos(omega k)."""
    X = draw_X(n_days, g)
    s = true_score(X, t, rho, day0, t2, omega)
    if NOISE_DF > 0:                                    # Student-t noise scaled to the same variance
        e = torch.randn(n_days, N, device=DEV, generator=g)
        chi = torch.distributions.Chi2(torch.tensor(NOISE_DF, device=DEV)).sample((n_days, N))
        e = e / torch.sqrt(chi / NOISE_DF) * np.sqrt((NOISE_DF - 2) / NOISE_DF)
    else:
        e = torch.randn(n_days, N, device=DEV, generator=g)
    y = s + noise_sd * e
    return X, y


def daily_rank_ic(score, y):
    rs = score.argsort(1).argsort(1).float()
    ry = y.argsort(1).argsort(1).float()
    rs, ry = rs - rs.mean(1, keepdim=True), ry - ry.mean(1, keepdim=True)
    return ((rs * ry).sum(1) / (rs.norm(dim=1) * ry.norm(dim=1))).mean().item()


def zs(y):
    return (y - y.mean(1, keepdim=True)) / y.std(1, keepdim=True)


def apply(phi, X, w, mu, chunk=64):
    """Scores of a linear model on features phi(X), computed day-chunk by day-chunk to bound memory."""
    return torch.cat([((phi(X[i:i + chunk]) - mu) @ w).reshape(-1, N) for i in range(0, len(X), chunk)])


def fit_ridge(Xtr, ytr, Xva, yva, Xte, rf=None, chunk=64):
    """Ridge on phi(X) (raw features or random features), Gram matrix accumulated over day chunks,
    penalty chosen by validation rank IC."""
    lams = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    phi = (lambda X: X.reshape(-1, F)) if rf is None else rf
    yz = zs(ytr)
    S, G, r, n = None, None, None, 0
    for i in range(0, len(Xtr), chunk):
        A = phi(Xtr[i:i + chunk]).double()
        b = yz[i:i + chunk].reshape(-1).double()
        if G is None:
            S, G, r = A.sum(0), A.T @ A, A.T @ b
        else:
            S, G, r = S + A.sum(0), G + A.T @ A, r + A.T @ b
        n += len(A)
    mu = S / n
    G = G - n * torch.outer(mu, mu)                    # centred Gram matrix (labels are daily z-scores, mean 0)
    r = r - mu * yz.sum().double()
    best = (-np.inf, None)
    for lam in lams:
        w = torch.linalg.solve(G + lam * n * torch.eye(G.shape[0], device=DEV, dtype=torch.float64), r).float()
        ic = daily_rank_ic(apply(phi, Xva, w, mu.float()), yva)
        if ic > best[0]:
            best = (ic, (w, mu.float()))
    w, mu = best[1]
    return apply(phi, Xte, w, mu)


def fit_mlp(Xtr, ytr, Xva, yva, Xte, width, seed, max_epochs=40, patience=4):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(F, width), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    A, b = Xtr.reshape(-1, F), zs(ytr).reshape(-1)
    best, best_state, bad = -np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(A), device=DEV)
        for i in range(0, len(A), 4096):
            j = perm[i:i + 4096]
            loss = ((net(A[j])[:, 0] - b[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ic = daily_rank_ic(net(Xva.reshape(-1, F))[:, 0].reshape(-1, N), yva)
        if ic > best:
            best, bad = ic, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net(Xte.reshape(-1, F))[:, 0].reshape(-1, N), ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-ic", type=float, default=0.05)
    ap.add_argument("--years", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="sim_capacity.csv")
    ap.add_argument("--drift-years", type=float, default=0.0,
                    help="years after which the truth has correlation 0.5 with today's (0 = stationary)")
    ap.add_argument("--test-years", type=int, default=10)
    ap.add_argument("--noise-df", type=float, default=0.0, help="Student-t label noise (0 = Gaussian)")
    ap.add_argument("--feat-corr", type=float, default=0.0, help="within-group correlation of the features")
    ap.add_argument("--mlp-seeds", type=int, default=1, help="average the MLP scores over this many seeds")
    args = ap.parse_args()
    global FEAT_CORR, NOISE_DF
    FEAT_CORR, NOISE_DF = args.feat_corr, args.noise_df
    out = JIAHENG_DIR / "results" / "diagnostics" / args.out
    # Pearson corr of s and s + e is 1 / sqrt(1 + sd^2); rank IC is close to Pearson for Gaussian data
    noise_sd = float(np.sqrt(1 / args.oracle_ic ** 2 - 1))
    rows = []
    for rep, rho, years in itertools.product(args.reps, args.rhos, args.years):
        t0 = time.time()
        t = teacher(1000 + rep)
        t2 = teacher(5000 + rep) if args.drift_years > 0 else None
        omega = float(np.pi / 3 / (args.drift_years * DAYS)) if args.drift_years > 0 else 0.0
        g = torch.Generator(device=DEV).manual_seed(rep * 7919 + int(rho * 100) * 31 + years)
        n_tr = years * DAYS
        X, y = make(n_tr, t, rho, noise_sd, g, day0=-n_tr, t2=t2, omega=omega)
        n_fit = int(0.8 * n_tr)
        Xtr, ytr, Xva, yva = X[:n_fit], y[:n_fit], X[n_fit:], y[n_fit:]
        Xte, yte = make(args.test_years * DAYS, t, rho, noise_sd, g, day0=0, t2=t2, omega=omega)
        oracle = daily_rank_ic(true_score(Xte, t, rho, 0, t2, omega), yte)
        gr = torch.Generator(device=DEV).manual_seed(rep)
        Wrf = torch.randn(F, 2048, device=DEV, generator=gr) / np.sqrt(F)
        rf = lambda Z: torch.cat([torch.cos(Z.reshape(-1, F) @ Wrf), torch.sin(Z.reshape(-1, F) @ Wrf)], 1)
        res = {"ridge": (fit_ridge(Xtr, ytr, Xva, yva, Xte), 0)}
        res["rf_ridge"] = (fit_ridge(Xtr, ytr, Xva, yva, Xte, rf=rf), 0)
        for w in (64, 512):
            fits = [fit_mlp(Xtr, ytr, Xva, yva, Xte, w, seed=rep * 100 + k) if k else
                    fit_mlp(Xtr, ytr, Xva, yva, Xte, w, seed=rep) for k in range(args.mlp_seeds)]
            sc = torch.stack([zs(f[0]) for f in fits]).mean(0) if args.mlp_seeds > 1 else fits[0][0]
            res[f"mlp_{w}"] = (sc, fits[0][1])
        for m, (sc, ep) in res.items():
            rows.append({"rep": rep, "rho": rho, "years": years, "model": m, "test_ic": daily_rank_ic(sc, yte),
                         "oracle_ic": oracle, "epochs": ep})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"rep {rep} rho {rho} years {years}: " + " ".join(f"{r['model']} {r['test_ic']:.4f}" for r in rows[-4:])
              + f" oracle {oracle:.4f} ({time.time() - t0:.0f}s)", flush=True)
        del X, y, Xtr, ytr, Xva, yva
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
