"""Covariance (risk model) comparison on the development period 2006-2015, alpha-free.

Protocol
    Rebalance every ``--step`` trading days from 2006-01-03 to 2015-12-21; universe = that day's PIT top 100, kept if
    the name has at least 200 daily returns in the trailing 252 (Hao's ``week_input`` rule; missing returns are set
    to 0 after standardisation). The panel is cut at 2015-12-31, so no holdout data is ever loaded into the study.
    Inputs end at the close of t. We trade at the close of t+1 and hold over t+2..t+6 (5 days). Every covariance is
    in 5-day units (daily estimates times 5).

Estimators
    baseline      instructor's notebook: 52 non-overlapping 5-day total returns, 0.8 S + 0.2 diag(S) + 1e-6 I on the
                  names without a missing weekly return (``eqdl.portfolio.risk.baseline_cov``)
    sample        daily sample correlation and stds (Hao's standardise / sample_corr), times 5
    lw            Ledoit-Wolf linear shrinkage on daily returns (Hao's ``lw_cov``)
    nls           Ledoit-Wolf (2020) analytical nonlinear shrinkage of the correlation eigenvalues
    det           Hao's Transformer denoiser, MSE on the oracle correction, retrained each year
    diffusion     Hao's conditional DDPM over the same correction, retrained each year
    e2e_gmv       (extra) Hao's decision-focused variant, realised-GMV-variance loss, retrained each year
    ipca          Hao's IPCA (K = 5) with characteristics rebuilt from our data layer

Criteria per date and estimator: realised variance (sum of squared daily portfolio returns over t+2..t+6) of the
long-only GMV with a 2% name cap and a 25% sector cap and of the unconstrained GMV, predicted variance, bias
(realised over predicted variance) for the GMV and for 100 random long-only portfolios, turnover.

Usage
    python run_risk_study.py [--smoke] [--n-jobs 8] [--step 5]
"""
import argparse
import logging
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from eqdl.data import build_dataset
from eqdl.paths import JIAHENG_DIR, use_hao_modules
from eqdl.portfolio.risk import baseline_cov
from eqdl.stats import bootstrap_test, paired_bootstrap_test

use_hao_modules()
import risk as RK  # noqa: E402  (Hao's researchers/hao/risk.py)

DEV_END = pd.Timestamp("2015-12-31")
FIRST, LAST = pd.Timestamp("2006-01-03"), pd.Timestamp("2015-12-21")
HOLD, LAG, WINDOW, MIN_OBS = 5, 1, 252, 200
ANN = 252 / HOLD
MAX_W, SECTOR_CAP = 0.02, 0.25
N_RANDOM = 100
N_DIAG = 64                                                      # next-year diagnostic spectra per retrain
OUT = JIAHENG_DIR / "results" / "risk"
COV_DIR = OUT / "cov"
CACHE = OUT / "cache"
LOG = JIAHENG_DIR / "logs" / "risk_study.log"
DL_KINDS = {"det": "det", "diffusion": "diffusion", "e2e_gmv": "gmv"}
STEPS = {"det": 1500, "diffusion": 3000, "gmv": 200}            # Hao's budgets (REPORT section 6 / notebook Part 9)
ESTIMATORS = ["baseline", "sample", "lw", "nls", "det", "diffusion", "e2e_gmv", "ipca"]
IPCA_STYLE = ["beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma", "downside_beta", "mom_12_1", "mom_4w",
              "std_3m", "ivol", "log_amt_20"]
log = logging.getLogger("risk")


# ----------------------------------------------------------------------------------------------------------- data
def load_dev():
    """Panel cut at 2015-12-31, PIT universe, sectors and the rebalance grid."""
    ds = build_dataset()
    p = ds.panel
    keep = p.dates <= DEV_END
    ret = p.total_return.loc[keep]
    uni = ds.universe.loc[keep]
    dates = ret.index
    grid_all = dates[(dates >= FIRST) & (dates <= LAST)]
    return ds, ret, uni, p.sector.to_dict(), dates, grid_all


def weekly_hist(tri: pd.DataFrame, pos: int, names) -> pd.DataFrame:
    """52 non-overlapping 5-day total returns ending at day pos (as the ladder's rolling book builds them)."""
    back = pos - HOLD * np.arange(52)[::-1]
    back = back[back - HOLD >= 0]
    idx = tri[names]
    return pd.DataFrame(idx.iloc[back].to_numpy() / idx.iloc[back - HOLD].to_numpy() - 1, idx.index[back], names)


def ipca_characteristics(ds, ret: pd.DataFrame) -> np.ndarray:
    """[L, dates, tickers] raw style characteristics known at the close of each day (11 of Hao's 12; no turnover)."""
    p = ds.panel
    keep = p.dates <= DEV_END
    tri = (1 + ret.fillna(0)).cumprod().where(p.prices["close"].loc[keep].notna())
    ex = ret.sub(p.ff["RF"].loc[keep], axis=0)
    mkt = p.ff["Mkt-RF"].loc[keep]
    neg = mkt < 0
    m_neg = mkt.where(neg)
    r_neg = ex.where(neg, axis=0)
    dn_cov = r_neg.rolling(WINDOW, min_periods=60).cov(m_neg)
    dn_var = m_neg.rolling(WINDOW, min_periods=60).var()
    beta = ds.loadings.beta[np.asarray(keep)]
    chars = [beta[..., k] for k in range(5)]
    chars += [dn_cov.div(dn_var, axis=0).to_numpy(),
              (tri.shift(21) / tri.shift(252) - 1).to_numpy(),
              (tri / tri.shift(20) - 1).to_numpy(),
              ret.rolling(63, min_periods=40).std().to_numpy(),
              ds.loadings.resid_vol.loc[keep].to_numpy(),
              np.log(p.dollar_volume.loc[keep].rolling(20, min_periods=10).mean()).to_numpy()]
    return np.stack(chars).astype(np.float64)


# ----------------------------------------------------------------------------------------------------------- estimators
def classical_covs(ret: pd.DataFrame, tri: pd.DataFrame, pos: int, members) -> dict:
    """Window input (Hao's WeekInput) and the non-learned 5-day covariances of one date.

    ``ret`` and ``tri`` are slices of the panel ending at the date (row ``pos`` of ``tri``)."""
    dt = ret.index[-1]
    inp = RK.week_input(ret, dt, members, window=WINDOW, min_obs=MIN_OBS)
    out = {"inp": inp}
    sd = inp.sd
    out["sample"] = HOLD * RK.rebuild_corr(inp.U, inp.lam) * np.outer(sd, sd)
    out["lw"] = HOLD * RK.lw_cov(inp.R)
    out["nls"] = HOLD * RK.rebuild_corr(inp.U, inp.d_nls) * np.outer(sd, sd)
    b = baseline_cov(weekly_hist(tri, pos, list(inp.cols)))
    out["baseline"] = (list(b.columns), b.to_numpy())
    return out


def ipca_one(R, Z, Z_now):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return HOLD * RK.ipca_cov(R, Z, Z_now, K=5)


def calibrate(kind: str, X, Y, M, eig, device: str, Xp, Mp, budget: float) -> dict:
    """Time box of one yearly fit (all seeds, training + predictions) against ``budget`` seconds.

    Times 50 optimiser steps of one seed after a 10-step warm-up, and one seed's predictions on ``Xp`` (the year's
    rebalance dates; the small next-year diagnostic is not counted). Hao's step budget is kept and seeds are dropped first
    (3 -> 2 -> 1); only if one seed still does not fit are the steps cut (not below 200). ``budget <= 0`` keeps
    Hao's full settings."""
    import torch
    den = RK.SpecDenoiser(RK.DenoiserConfig(kind=kind, steps=10, seeds=(0,)), device).fit(X, Y, M, eig=eig)
    t0 = time.time()
    den = RK.SpecDenoiser(RK.DenoiserConfig(kind=kind, steps=50, seeds=(0,)), device).fit(X, Y, M, eig=eig)
    per_step = (time.time() - t0) / 50
    t0 = time.time()
    den.predict(Xp, Mp)
    pred_s = time.time() - t0
    del den
    if device == "cuda":
        torch.cuda.empty_cache()
    steps, one = STEPS[kind], per_step * STEPS[kind] + pred_s
    seeds = 3 if budget <= 0 else int(min(3, max(1, budget // one)))
    if budget > 0 and one > budget:
        steps = max(200, int((budget - pred_s) / per_step))
    return {"steps": steps, "seeds": tuple(range(seeds)), "per_step_s": per_step, "predict_s": pred_s,
            "full_fit_s_est": 3 * one}


def learned_corrections(ret: pd.DataFrame, grid, inputs: dict, device: str, smoke: bool,
                        budget: float) -> tuple:
    """Yearly retrained denoisers: predictions r (log-eigenvalue corrections) per model and date, and a fit log."""
    import torch
    part = CACHE / "dl_preds.pkl"
    if part.exists():
        with open(part, "rb") as fh:
            state = pickle.load(fh)
        log.info("resuming DL: %d yearly fits done", len(state["logs"]))
    else:
        state = {"preds": {m: {} for m in DL_KINDS}, "logs": [], "steps": None}
    t0 = time.time()
    sample_path = (CACHE if smoke else JIAHENG_DIR / "results" / "risk" / "cache") / "spec_samples.pkl"
    if sample_path.exists():
        with open(sample_path, "rb") as fh:
            samples = pickle.load(fh)
    else:
        weeks = ret.index[WINDOW::HOLD]                       # every 5th day from 1999; build_samples drops late ones
        if smoke:
            weeks = weeks[::8]
        samples = RK.build_samples(ret, weeks, window=WINDOW, horizon=63, draws=8, keep_eig=True, loss_days=21)
        with open(sample_path, "wb") as fh:
            pickle.dump(samples, fh, protocol=pickle.HIGHEST_PROTOCOL)
    log.info("%d training spectra (last target end %s) in %.0fs", len(samples),
             max(s.target_end for s in samples).date(), time.time() - t0)
    assert max(s.target_end for s in samples) <= DEV_END
    starts = pd.Series(grid, index=grid).groupby(grid.year).first().tolist()
    for i, t_re in enumerate(starts):
        if i < len(state["logs"]):
            continue
        t_end = starts[i + 1] if i + 1 < len(starts) else grid[-1] + pd.Timedelta(days=1)
        train = [s for s in samples if s.target_end < t_re]     # target window ended strictly before the retrain
        X, Y, M = RK.stack(train)
        eig = RK.stack_eig(train)
        block = [d for d in grid if t_re <= d < t_end]
        Xb, _, Mb = RK.stack([RK.SpecSample(RK.spectrum_feats(inputs[d].lam, inputs[d].d_nls, WINDOW),
                                            np.zeros(len(inputs[d].lam), np.float32), d) for d in block])
        # diagnostic only (no choice depends on it): oracle MSE on at most N_DIAG spectra whose target ends next year
        nxt = [s for s in samples if t_re <= s.target_end < t_end]
        if len(nxt) > N_DIAG:
            keep = np.random.default_rng(i).choice(len(nxt), N_DIAG, replace=False)
            nxt = [nxt[k] for k in sorted(keep)]
        Xn, Yn, Mn = RK.stack(nxt) if nxt else (None, None, None)
        if state["steps"] is None:
            state["steps"] = {}
            for name, kind in DL_KINDS.items():
                c = calibrate(kind, X, Y, M, eig if kind == "gmv" else None, device, Xb, Mb, budget)
                if smoke:
                    c["steps"], c["seeds"] = 30, (0,)
                state["steps"][kind] = c
                log.info("time box %s: %.3fs/step, predict %.1fs per seed, Hao's budget (%d steps x 3 seeds) ~ %.0fs"
                         " -> %d steps x %d seeds", name, c["per_step_s"], c["predict_s"], STEPS[kind],
                         c["full_fit_s_est"], c["steps"], len(c["seeds"]))
        row = {"retrain": t_re.date(), "train_spectra": len(train), "dates_scored": len(block)}
        if nxt:
            row["oracle_mse_nls_next"] = float((Yn ** 2)[Mn].mean())
        for name, kind in DL_KINDS.items():
            tf = time.time()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            c = state["steps"][kind]
            cfg = RK.DenoiserConfig(kind=kind, steps=c["steps"], seeds=c["seeds"], n_samples=8 if smoke else 32)
            den = RK.SpecDenoiser(cfg, device).fit(X, Y, M, eig=eig if kind == "gmv" else None)
            r, _ = den.predict(Xb, Mb)
            for j, d in enumerate(block):
                state["preds"][name][d] = r[j, :len(inputs[d].lam)].astype(np.float64)
            if nxt:
                rn, _ = den.predict(Xn, Mn)
                row[f"oracle_mse_{name}_next"] = float(((rn - Yn) ** 2)[Mn].mean())
            row[f"fit_s_{name}"] = time.time() - tf
            row[f"loss_{name}"] = float(np.mean(den.losses))
            if device == "cuda":
                row[f"peak_mb_{name}"] = torch.cuda.max_memory_allocated() / 2 ** 20
            del den
            if device == "cuda":
                torch.cuda.empty_cache()
        state["logs"].append(row)
        with open(part, "wb") as fh:
            pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
        log.info("retrain %s: %d spectra, %d dates | %s", t_re.date(), len(train), len(block),
                 ", ".join(f"{k}={v:.4g}" for k, v in row.items() if isinstance(v, float)))
    return state["preds"], pd.DataFrame(state["logs"]), state["steps"]


# ----------------------------------------------------------------------------------------------------------- portfolios
def gmv_capped(S: np.ndarray, sec_codes: np.ndarray):
    """Long-only minimum variance, 2% per name, 25% per sector; returns (weights, status)."""
    import cvxpy as cp
    n = len(S)
    if n * MAX_W < 1 - 1e-9:
        return np.full(n, np.nan), "too_few_names"
    e, V = np.linalg.eigh((S + S.T) / 2)
    F = V * np.sqrt(np.clip(e, 0, None))
    scale = 1.0 / np.sqrt(np.trace(S) / n)
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0, w <= MAX_W]
    for s in np.unique(sec_codes):
        cons.append(cp.sum(w[sec_codes == s]) <= SECTOR_CAP)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(scale * (F.T @ w))), cons)
    for solver in ("CLARABEL", "OSQP", "SCS"):
        try:
            prob.solve(solver=solver)
            if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
                x = np.clip(w.value, 0, None)
                return x / x.sum(), prob.status if solver == "CLARABEL" else f"{prob.status}_{solver}"
        except Exception:
            continue
    return np.full(n, np.nan), "failed"


def gmv_unconstrained(S: np.ndarray) -> np.ndarray:
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def evaluate_date(dt, covs: dict, sectors: dict, fut: pd.DataFrame, seed: int) -> list:
    """One date: GMV portfolios of every estimator and the realised / predicted variances."""
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        common = sorted(set.intersection(*[set(c) for c, _ in covs.values()]))
        R = fut.fillna(0.0)                                    # a missing horizon return (delisting) counts as 0
        rng = np.random.default_rng(seed)
        W_rand = rng.dirichlet(np.ones(len(common)), size=N_RANDOM)
        rows, weights = [], {}
        for est, (cols, S) in covs.items():
            cols = list(cols)
            sec = pd.factorize(pd.Series([sectors.get(c, "Unknown") for c in cols]))[0]
            Rm = R[cols].to_numpy()
            row = {"date": dt, "estimator": est, "n_names": len(cols)}
            for tag, (w, status) in {"gmv": gmv_capped(S, sec), "ugmv": (gmv_unconstrained(S), "closed_form")}.items():
                pr = Rm @ w
                row[f"rv_{tag}"] = float(np.sum(pr ** 2))
                row[f"ret_{tag}"] = float(np.prod(1 + pr) - 1)
                row[f"pred_{tag}"] = float(w @ S @ w)
                row[f"status_{tag}"] = status
                row[f"n_held_{tag}"] = int(np.sum(w > 1e-5)) if np.isfinite(w).all() else 0
                row[f"gross_{tag}"] = float(np.abs(w).sum())
                weights[(est, tag)] = pd.Series(w, cols)
            ix = [cols.index(c) for c in common]
            Sc = S[np.ix_(ix, ix)]
            prc = R[common].to_numpy() @ W_rand.T              # [5, N_RANDOM]
            rv_r = (prc ** 2).sum(0)
            pv_r = np.einsum("ki,ij,kj->k", W_rand, Sc, W_rand)
            ratio = rv_r / pv_r
            row["bias_rand_mean"] = float(ratio.mean())
            row["bias_rand_median"] = float(np.median(ratio))
            row["bias_rand_logmean"] = float(np.log(ratio).mean())
            row["bias_rand_pooled"] = float(rv_r.sum() / pv_r.sum())
            rows.append(row)
    return rows, weights


# ----------------------------------------------------------------------------------------------------------- saving
def save_covs(store: dict, grid, path: Path):
    """One npz per estimator: dates, per-date ticker lists and the 5-day covariance matrices as float32."""
    dates = [d for d in grid if d in store]
    n = np.array([len(store[d][0]) for d in dates], np.int32)
    tick = np.concatenate([np.asarray(store[d][0], dtype=str) for d in dates])
    flat = np.concatenate([np.asarray(store[d][1], np.float32).ravel() for d in dates])
    np.savez_compressed(path, dates=np.array([d.strftime("%Y-%m-%d") for d in dates]), n=n, tickers=tick,
                        cov=flat, units=np.array("5-day total-return covariance (daily x 5)"))


def load_covs(path) -> dict:
    """Inverse of ``save_covs``: {Timestamp: DataFrame} in 5-day units."""
    z = np.load(path)
    out, i, j = {}, 0, 0
    for d, n in zip(z["dates"], z["n"]):
        t = list(z["tickers"][i:i + n])
        out[pd.Timestamp(d)] = pd.DataFrame(z["cov"][j:j + n * n].reshape(n, n).astype(np.float64), t, t)
        i, j = i + n, j + n * n
    return out


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    piv = {k: df.pivot(index="date", columns="estimator", values=k) for k in ("rv_gmv", "rv_ugmv")}
    for est in [e for e in ESTIMATORS if e in df.estimator.unique()]:
        d = df[df.estimator == est].set_index("date").sort_index()
        row = {"estimator": est, "n_dates": len(d), "n_names": d.n_names.mean()}
        for tag in ("gmv", "ugmv"):
            rv = d[f"rv_{tag}"].dropna()
            ci = bootstrap_test(rv.to_numpy(), "mean", n_boot=10000, seed=0).ci
            row[f"vol_{tag}"] = np.sqrt(ANN * rv.mean())
            row[f"vol_{tag}_lo"], row[f"vol_{tag}_hi"] = np.sqrt(ANN * max(ci[0], 0)), np.sqrt(ANN * ci[1])
            row[f"vol5d_{tag}"] = d[f"ret_{tag}"].std() * np.sqrt(ANN)
            b = d[f"rv_{tag}"] / d[f"pred_{tag}"]
            row[f"bias_{tag}_mean"] = b.mean()
            row[f"bias_{tag}_pooled"] = d[f"rv_{tag}"].sum() / d[f"pred_{tag}"].sum()
            row[f"bias_{tag}_z_std"] = (d[f"ret_{tag}"] / np.sqrt(d[f"pred_{tag}"])).std()
            row[f"turnover_{tag}"] = d[f"turnover_{tag}"].mean()
            row[f"n_held_{tag}"] = d[f"n_held_{tag}"].mean()
            for ref in ("nls", "lw", "baseline"):
                if ref == est or ref not in piv[f"rv_{tag}"]:
                    continue
                res = paired_bootstrap_test(piv[f"rv_{tag}"][est], piv[f"rv_{tag}"][ref], "mean",
                                            alternative="two-sided", n_boot=10000, seed=0)
                row[f"dvar_{tag}_vs_{ref}"] = ANN * res.estimate
                row[f"rel_dvar_{tag}_vs_{ref}"] = res.estimate / piv[f"rv_{tag}"][ref].mean()
                row[f"p_{tag}_vs_{ref}"] = res.p_value
                row[f"block_{tag}_vs_{ref}"] = res.block_length
        row["status_failed_gmv"] = int((~d.status_gmv.astype(str).str.startswith("optimal")).sum())
        row["bias_rand_mean"] = d.bias_rand_mean.mean()
        row["bias_rand_pooled"] = d.bias_rand_pooled.mean()
        row["bias_rand_logmean"] = d.bias_rand_logmean.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("estimator")


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--step", type=int, default=HOLD)
    ap.add_argument("--no-dl", action="store_true")
    ap.add_argument("--budget", type=float, default=180.0, help="seconds per yearly fit of one model (0 = Hao's)")
    ap.add_argument("--tag", default="", help="write to results/risk/<tag>/ (variants)")
    args = ap.parse_args()
    global OUT, COV_DIR, CACHE
    global LOG
    if args.smoke or args.tag:
        OUT = OUT / ("smoke" if args.smoke else args.tag)
        COV_DIR, CACHE = OUT / "cov", OUT / "cache"
        LOG = LOG.with_name(f"risk_study_{args.tag}.log") if args.tag else LOG
    for d in (OUT, COV_DIR, CACHE, LOG.parent):
        d.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout)]
    if not args.smoke:
        handlers.append(logging.FileHandler(LOG))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", handlers=handlers)
    from joblib import Parallel, delayed
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(8 / 121)       # unified memory: keep this job under ~8 GB
    timing = {}

    t0 = time.time()
    ds, ret, uni, sectors, dates, grid_all = load_dev()
    grid = grid_all[::args.step]
    if args.smoke:
        grid = grid[grid.year.isin([2008, 2014])][::4]
    assert ret.index.max() <= DEV_END
    tri = (1 + ret.fillna(0)).cumprod().where(ds.panel.prices["close"].loc[ret.index].notna())
    log.info("dev panel %s..%s, %d rebalance dates %s..%s", ret.index[0].date(), ret.index[-1].date(), len(grid),
             grid[0].date(), grid[-1].date())

    # classical estimators
    t1 = time.time()
    pos_of = {d: dates.get_loc(d) for d in grid}
    members = {d: list(uni.columns[uni.loc[d].to_numpy()]) for d in grid}
    def sl(d):
        p, m = pos_of[d], members[d]
        return ret.iloc[p - WINDOW - 5:p + 1][m], tri.iloc[max(0, p - 53 * HOLD - 5):p + 1][m]
    cls = Parallel(n_jobs=args.n_jobs, batch_size=4)(
        delayed(classical_covs)(*sl(d), len(sl(d)[1]) - 1, members[d]) for d in grid)
    cls = dict(zip(grid, cls))
    inputs = {d: c["inp"] for d, c in cls.items()}
    covs = {e: {} for e in ESTIMATORS}
    for d, c in cls.items():
        cols = list(c["inp"].cols)
        for e in ("sample", "lw", "nls"):
            covs[e][d] = (cols, c[e])
        covs["baseline"][d] = c["baseline"]
    timing["classical (baseline+sample+lw+nls)"] = time.time() - t1
    log.info("classical covariances in %.0fs; names per date %.1f (baseline %.1f)", timing[
        "classical (baseline+sample+lw+nls)"], np.mean([len(inputs[d].cols) for d in grid]),
        np.mean([len(covs["baseline"][d][0]) for d in grid]))

    # IPCA
    t1 = time.time()
    chars = ipca_characteristics(ds, ret)
    sec_codes, sec_names = pd.factorize(pd.Series(sectors).reindex(ret.columns).fillna("Unknown"))
    col = {c: j for j, c in enumerate(ret.columns)}
    def ipca_jobs():
        for d in grid:
            inp = inputs[d]
            j = np.array([col[c] for c in inp.cols])
            p = pos_of[d]
            days = np.arange(p - len(inp.R) + 1, p + 1)      # characteristics of day q - 1 explain the return of q
            Z = np.stack([RK.instruments(chars[:, q - 1][:, j].T, sec_codes[j], len(sec_names)) for q in days])
            Z_now = RK.instruments(chars[:, p][:, j].T, sec_codes[j], len(sec_names))
            yield inp.R, Z, Z_now
    ip = Parallel(n_jobs=args.n_jobs, batch_size=4)(delayed(ipca_one)(*a) for a in ipca_jobs())
    for d, S in zip(grid, ip):
        covs["ipca"][d] = (list(inputs[d].cols), S)
    timing["ipca"] = time.time() - t1
    log.info("IPCA in %.0fs", timing["ipca"])

    # learned denoisers
    fit_log = pd.DataFrame()
    if not args.no_dl:
        t1 = time.time()
        preds, fit_log, steps = learned_corrections(ret, grid, inputs, device, args.smoke, args.budget)
        for name in DL_KINDS:
            for d in grid:
                inp = inputs[d]
                C = RK.rebuild_corr(inp.U, inp.d_nls * np.exp(preds[name][d]))
                covs[name][d] = (list(inp.cols), HOLD * C * np.outer(inp.sd, inp.sd))
        timing["dl (samples + 10 yearly fits x 3 models)"] = time.time() - t1
        for name in DL_KINDS:
            if f"fit_s_{name}" in fit_log:
                timing[f"{name} fits total"] = float(fit_log[f"fit_s_{name}"].sum())
        fit_log.to_csv(OUT / "dl_fit_log.csv", index=False)
        pd.DataFrame(steps).T.to_csv(OUT / "dl_time_box.csv")
        log.info("DL in %.0fs, settings used %s", time.time() - t1, steps)
    covs = {e: v for e, v in covs.items() if v}

    # save covariances
    t1 = time.time()
    for e, store in covs.items():
        save_covs(store, grid, COV_DIR / f"{e}.npz")
    log.info("covariances saved in %.0fs", time.time() - t1)

    # portfolios
    t1 = time.time()
    fut = {d: ret.iloc[pos_of[d] + LAG + 1: pos_of[d] + LAG + 1 + HOLD] for d in grid}
    assert all(len(f) == HOLD and f.index.max() <= DEV_END for f in fut.values())
    res = Parallel(n_jobs=args.n_jobs, batch_size=2)(
        delayed(evaluate_date)(d, {e: covs[e][d] for e in covs}, sectors, fut[d], i) for i, d in enumerate(grid))
    rows = [r for rs, _ in res for r in rs]
    df = pd.DataFrame(rows)
    # turnover of GMV weights (two-way L1 change, no drift)
    wl = []
    for e in covs:
        for tag in ("gmv", "ugmv"):
            prev = pd.Series(dtype=float)
            tv = {}
            for d, (_, W) in zip(grid, res):
                w = W[(e, tag)].fillna(0.0)
                tv[d] = np.nan if prev.empty else float(w.sub(prev, fill_value=0).abs().sum())
                prev = w
                wl.append(pd.DataFrame({"date": d, "estimator": e, "portfolio": tag, "ticker": w.index,
                                        "weight": w.to_numpy()}))
            m = df.estimator == e
            df.loc[m, f"turnover_{tag}"] = df.loc[m, "date"].map(tv)
    timing["portfolios (all estimators)"] = time.time() - t1
    log.info("portfolios in %.0fs", timing["portfolios (all estimators)"])
    df.to_parquet(OUT / "risk_study.parquet")
    pd.concat(wl).to_parquet(OUT / "gmv_weights.parquet")

    summ = summarise(df)
    summ.to_csv(OUT / "risk_summary.csv")
    timing["total"] = time.time() - t0
    pd.Series(timing).rename("seconds").to_csv(OUT / "timing.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["vol_gmv", "vol_gmv_lo", "vol_gmv_hi", "bias_gmv_mean", "bias_rand_mean", "p_gmv_vs_nls", "p_gmv_vs_lw",
            "vol_ugmv", "bias_ugmv_mean", "p_ugmv_vs_nls", "p_ugmv_vs_lw", "turnover_gmv"]
    log.info("summary\n%s", summ[[c for c in cols if c in summ]].round(4).to_string())
    log.info("timing (s)\n%s", pd.Series(timing).round(0).to_string())
    log.info("done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
