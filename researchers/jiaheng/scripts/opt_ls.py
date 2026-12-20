"""Cost-aware market-neutral long-short optimiser for the adopted deep signal.

Each day t (decision at the close of t, trade at the close of t+1, so the book earns returns from t+2):

    max_w   alpha' w  -  kappa * sum_i [ c_i |w_i - w0_i|  +  k_i |w_i - w0_i|^1.5 ]
    s.t.    1'w = 0,  beta_mkt' w = 0  (or all five FF5 betas),  sector dummies' w = 0,
            ||w||_1 <= 2,  |w_i| <= cap,  |w_i - w0_i| * AUM <= 5% ADV_i,  w' Sigma w <= (vol / sqrt(252))^2

alpha_i = IC * sigma_i * sqrt(5) * f(z_i) (Grinold, five-day horizon of the label), z the within-day z-score of the
signal after an optional EMA of half-life ``hl``, f the forecast mapping (``--mapping``). c_i = half-spread +
commission + half of the sell-side fees, k_i = Y * sigma_i * sqrt(AUM / ADV_i) (square-root impact). Sigma is the
FF5 factor model B F B' + diag(resid var) with F the trailing 252-day factor covariance, or a weekly estimator from
results/risk (``--cov``), forward filled to days. w0 is the previous target. Realised PnL and costs are computed
exactly as in ls_grid.py (sells pay SEC and TAF fees, shorts pay borrow).

    python opt_ls.py --tune                  # kappa x half-life grid on 2003-2005 (bagged MLP tuning scores)
    python opt_ls.py --hl 2 --kappa 1        # one configuration on the development period
"""
import argparse
import itertools

import cvxpy as cp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eqdl.alpha import build_alpha_panel
from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR
from ls_grid import book_costs, fee_series, summarise

RES = JIAHENG_DIR / "results"
OUT = RES / "monetisation"
IC = 0.028


def cs_z(s, mask):
    s = np.where(mask, s, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True)


def load(period: str):
    p = build_alpha_panel()
    ds = build_dataset()
    if period == "tune":
        raw = np.load(RES / "dl" / "scores_T_A_mlp_S2_bag20.npy")
        z = cs_z(raw, p.mask)
        keep = np.isfinite(z).any(1) & (p.dates >= "2003-01-01") & (p.dates <= "2005-12-31")
        sig = pd.DataFrame(z[keep], p.dates[keep], p.tickers)
    elif period == "holdout":                                       # 2016-2020, run once (Dec 20)
        z = cs_z(np.load(RES / "dl" / "scores_W_mlp_S2fb_w8_bag20_holdout.npy"), p.mask)
        keep = np.isfinite(z).any(1) & (p.dates >= "2016-01-01")
        sig = pd.DataFrame(z[keep], p.dates[keep], p.tickers)
    else:
        sig = pd.read_parquet(RES / "signals" / "dl_bag_w8.parquet")
    dates, tick = sig.index, sig.columns
    zz = np.load(RES / "tcost" / "inputs.npz")
    zi, ti = pd.DatetimeIndex(zz["dates"]).get_indexer(dates), pd.Index(zz["tickers"]).get_indexer(tick)
    d = {k: pd.DataFrame(zz[k][zi][:, ti], dates, tick) for k in
         ("half_spread", "half_spread_edge", "sigma", "adv", "price")}
    d["sig"] = sig
    if period in ("dev", "holdout"):                                # instructor baseline (ladder R9) for comparison
        v0 = cs_z(np.load(RES / "dl" / ("scores_v0.npy" if period == "dev" else "scores_H_v0.npy")), p.mask)
        d["sig_v0"] = pd.DataFrame(v0, p.dates, p.tickers).reindex(index=sig.index, columns=sig.columns)
    if period == "holdout":                                         # sensitivity: all features every year
        s1 = cs_z(np.load(RES / "dl" / "scores_W_mlp_S1_w8_bag20_holdout.npy"), p.mask)
        d["sig_s1"] = pd.DataFrame(s1, p.dates, p.tickers).reindex(index=sig.index, columns=sig.columns)
    d["uni"] = ds.universe.reindex(index=dates, columns=tick).fillna(False).astype(bool)
    d["ret"] = ds.panel.total_return.reindex(columns=tick)
    L = ds.loadings
    li, di = L.tickers.get_indexer(tick), L.dates.get_indexer(dates)
    d["B"] = L.beta[di][:, li, :]                                   # (T, N, 5)
    d["rv"] = L.resid_vol.reindex(index=dates, columns=tick).to_numpy()
    ff = ds.panel.ff[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]] if "Mkt-RF" in ds.panel.ff else ds.panel.ff.iloc[:, :5]
    fc = ff.rolling(252, min_periods=120).cov()
    d["F"] = np.stack([fc.loc[t].to_numpy() for t in dates])
    d["sector"] = ds.panel.sector.reindex(tick).fillna("Unknown")
    d["sec31"], d["taf"] = fee_series(dates)
    return d


def load_cov(name, dates, tick):
    """Weekly covariance estimator from results/risk (flattened npz), forward filled to the days."""
    f = next(f for f in (RES / "risk" / "vae" / "cov" / f"{name}.npz", RES / "risk" / "budget600" / "cov" / f"{name}.npz")
             if f.exists())
    z = np.load(f)
    off = np.concatenate([[0], np.cumsum(z["n"])])
    coff = np.concatenate([[0], np.cumsum(z["n"] ** 2)])
    wd = pd.DatetimeIndex(z["dates"])
    scale = 1 / 5 if "5-day" in str(z["units"]) else 1.0          # stored as daily x 5
    pos = wd.searchsorted(dates, side="right") - 1
    out = {}
    for t, k in zip(dates, pos):
        if k < 0:
            continue
        tk = z["tickers"][off[k]:off[k + 1]]
        n = len(tk)
        out[t] = (pd.Index(tk), z["cov"][coff[k]:coff[k + 1]].reshape(n, n) * scale)
    return out


def mapping(z, kind):
    if kind == "z":
        return z
    if kind == "winsor":
        return np.clip(z, -2, 2)
    if kind == "sqrt":
        return np.sign(z) * np.sqrt(np.abs(z))
    r = (pd.Series(z).rank().to_numpy() - 0.5) / len(z)
    if kind == "rank":
        return (r - 0.5) * np.sqrt(12)
    if kind == "quantile":
        return np.where(r > 0.8, 1.0, np.where(r < 0.2, -1.0, 0.0))
    raise ValueError(kind)


def run_book(d, hl, kappa, aum=1e7, y_imp=1.0, cap=0.03, vol=0.10, neutral="bs", kind="z", cov=None,
             commission_bp=0.5, signal="bag", long_only=False, te=0.05):
    """long_only: fully invested, w >= 0, w_i <= 5%, tracking error to the equal-weight universe <= te."""
    s0 = {"bag": d["sig"]}.get(signal) if signal == "bag" else d[f"sig_{signal}"]
    sig = s0 if hl == 0 else s0.ewm(halflife=hl, min_periods=1).mean()
    S, U = sig.to_numpy(), d["uni"].to_numpy()
    sec = pd.get_dummies(d["sector"]).astype(float).to_numpy()
    hs, sg, adv, px = (d[k].to_numpy() for k in ("half_spread", "sigma", "adv", "price"))
    sec31, taf = d["sec31"].to_numpy(), d["taf"].to_numpy()
    covs = load_cov(cov, sig.index, sig.columns) if cov else None
    W = np.zeros(S.shape)
    w_prev = np.zeros(S.shape[1])
    tc, fails, holds = [], 0, 0
    for t in range(len(S)):
        m = U[t] & np.isfinite(S[t]) & np.isfinite(sg[t]) & np.isfinite(d["rv"][t]) & np.isfinite(d["B"][t]).all(1) \
            & (adv[t] > 0) & np.isfinite(hs[t])
        if m.sum() < 20 or not np.isfinite(d["F"][t]).all():
            W[t] = w_prev * 0
            continue
        idx = np.flatnonzero(m)
        z = S[t][m]
        z = (z - z.mean()) / z.std()
        a = IC * sg[t][m] * np.sqrt(5) * mapping(z, kind)
        c = hs[t][m] + commission_bp / 1e4 + 0.5 * (sec31[t] + taf[t] / px[t][m])
        k = y_imp * sg[t][m] * np.sqrt(aum / adv[t][m])
        B = d["B"][t][m]
        w0 = w_prev[idx]
        w = cp.Variable(len(idx))
        dw = w - w0
        if long_only:
            cons = [cp.sum(w) == 1, w >= 0, w <= 0.05, cp.abs(dw) * aum <= 0.05 * adv[t][m]]
            x = w - 1.0 / len(idx)                    # active weights against the equal-weight universe
            lim = te
        else:
            cons = [cp.sum(w) == 0, cp.norm1(w) <= 2, cp.abs(w) <= cap, cp.abs(dw) * aum <= 0.05 * adv[t][m]]
            cons += [B.T @ w == 0] if neutral == "ff5" else [B[:, 0] @ w == 0]
            Ds = sec[m][:, sec[m].sum(0) > 0]
            cons += [Ds.T @ w == 0]
            x, lim = w, vol
        if covs is not None and sig.index[t] in covs:
            tk, C = covs[sig.index[t]]
            j = tk.get_indexer(sig.columns[idx])
            ok = j >= 0
            Cm = np.diag(np.where(ok, 0, (d["rv"][t][m]) ** 2))
            Cm[np.ix_(ok, ok)] = C[np.ix_(j[ok], j[ok])]
            Lc = np.linalg.cholesky(Cm + 1e-10 * np.eye(len(idx)))
            risk = cp.sum_squares(Lc.T @ x)
        else:
            Fl = np.linalg.cholesky(d["F"][t] + 1e-12 * np.eye(5))
            risk = cp.sum_squares(Fl.T @ (B.T @ x)) + cp.sum_squares(cp.multiply(d["rv"][t][m], x))
        cons += [risk <= (lim / np.sqrt(252)) ** 2]
        obj = a @ w - kappa * (c @ cp.abs(dw) + k @ cp.power(cp.abs(dw), 1.5))
        ok = False
        for cs in (cons, cons[:3] + cons[4:]):          # second try drops the participation limit (counted in fails)
            prob = cp.Problem(cp.Maximize(obj), cs)
            try:
                prob.solve(solver=cp.CLARABEL)
                ok = w.value is not None and prob.status in ("optimal", "optimal_inaccurate")
            except cp.SolverError:
                ok = False
            if ok:
                break
            fails += cs is cons                         # days on which the full problem was infeasible
        if not ok:
            holds += 1
            wn = w0
        else:
            wn = np.where(np.abs(w.value) < 1e-7, 0.0, w.value)
        W[t] = 0
        W[t, idx] = wn
        w_prev = W[t].copy()
        if np.abs(wn).sum() > 1e-6:
            tc.append(np.corrcoef(wn * sg[t][m], a / sg[t][m])[0, 1])   # Clarke et al. transfer coefficient
    Wf = pd.DataFrame(W, sig.index, sig.columns)
    daily = book_costs(Wf, d, 1, aum, y_imp, "lit", commission_bp, 50.0)
    return daily, float(np.nanmean(tc)) if tc else np.nan, (fails, holds), Wf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--holdout", action="store_true", help="2016-2020, frozen design (run once)")
    ap.add_argument("--hl", type=int, default=0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--configs", default="base", help="base | mapping | neutral | cov | capacity")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--neutral", default="bs", help="bs (dollar, beta, sector) or ff5 (dollar, five betas, sector)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    period = "tune" if args.tune else "holdout" if args.holdout else "dev"
    d = load(period)
    print(period, d["sig"].shape, "F finite", np.isfinite(d["F"]).all((1, 2)).mean().round(3),
          "resid vol median", np.nanmedian(d["rv"]).round(4), flush=True)
    if args.tune:
        cells = [dict(hl=h, kappa=k) for h, k in itertools.product([0, 2, 5], [0.5, 1, 2, 4, 8])]
        tag = "_tune"
    else:
        base = dict(hl=args.hl, kappa=args.kappa, neutral=args.neutral)
        cells = {"base": [base],
                 "mapping": [dict(base, kind=k) for k in ("z", "winsor", "sqrt", "rank", "quantile")],
                 "neutral": [dict(base, neutral=n) for n in ("bs", "ff5")],
                 "cov": [dict(base, cov=c) for c in ("sample", "lw", "nls", "ipca", "det", "diffusion", "e2e_gmv",
                                                     "vae_factor", "vae_spec", "vae_matrix")
                         if any((RES / "risk" / t / "cov" / f"{c}.npz").exists() for t in ("vae", "budget600"))],
                 "compare": [dict(base, signal=s, long_only=lo) for s in ("bag", "v0") for lo in (False, True)]
                 + ([dict(base, signal="s1", long_only=lo) for lo in (False, True)] if args.holdout else []),
                 "capacity": [dict(base, aum=a, y_imp=y) for a in (1e6, 1e7, 5e7, 1e8, 1e9) for y in (0.5, 1.0, 1.5)],
                 }[args.configs]
        tag = f"_{args.configs}" + ("_ff5" if args.neutral == "ff5" and args.configs != "neutral" else "") \
            + ("_holdout" if args.holdout else "")

    def one(cfg):
        daily, tc, fails, Wf = run_book(d, **cfg)
        row = summarise(daily, **{k: str(v) for k, v in cfg.items()})
        row.update(tc=tc, relaxed=fails[0], held=fails[1], gross_exposure=Wf.abs().sum(1).mean())
        daily.to_parquet(OUT / "daily" / f"opt{tag}_{'_'.join(f'{k}{v}' for k, v in cfg.items())}.parquet")
        return row
    (OUT / "daily").mkdir(exist_ok=True)
    rows = Parallel(n_jobs=min(args.workers, len(cells)))(delayed(one)(c) for c in cells)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"opt{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = [c for c in df.columns if c in ("hl", "kappa", "kind", "neutral", "cov", "aum", "y_imp")] + \
        ["sharpe_gross", "sharpe_net", "sharpe_net_lo", "sharpe_net_hi", "ann_gross", "ann_spread", "ann_fees",
         "ann_impact", "ann_net", "vol", "turnover_per_year", "tc", "relaxed", "held", "gross_exposure"]
    print(df[cols].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
