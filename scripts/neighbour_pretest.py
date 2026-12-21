"""Neighbour-mean pretest for relation models (lecture advice: test the graph before training a GNN).

For three signals x (the ridge score, the past 5-day residual return, the past 21-day residual return) and three
graphs (industry, residual-correlation kNN, their union as used by the GAT), the neighbour mean m_i = mean of x
over i's neighbours inside today's universe. Reported: the IC of m, and the IC of m after projecting out x each
day (incremental information). A GNN only has something to learn if the second number is positive.

    python neighbour_pretest.py
"""
import numpy as np
import pandas as pd
import torch

from eqdl.alpha import build_alpha_panel, ic_series
from eqdl.data import build_dataset, load_metadata
from eqdl.dl.data import correlation_graph
from eqdl.paths import JIAHENG_DIR
from eqdl.stats import bootstrap_test


def main():
    p = build_alpha_panel()
    ds = build_dataset()
    tick = p.tickers
    days = np.flatnonzero((p.dates >= "2006-01-01") & (p.dates <= "2015-12-21"))
    union = correlation_graph(p, device="cpu")[days]                       # [D, N, N]
    meta = load_metadata().reindex(tick)
    grp = meta["industry"].fillna(meta["sector"]).fillna("NA")
    codes = torch.as_tensor(pd.factorize(grp)[0])
    industry = (codes[:, None] == codes[None, :]) & ~torch.eye(len(tick), dtype=torch.bool)
    knn = union & ~industry[None]
    res = ds.resid.reindex(index=p.dates, columns=tick)
    sig = {"ridge score": np.load(JIAHENG_DIR / "results" / "dl" / "scores_bench_ridge_S2_w8.npy")[days],
           "past 5-day residual": res.rolling(5).sum().to_numpy(np.float32)[days],
           "past 21-day residual": res.rolling(21).sum().to_numpy(np.float32)[days]}
    m = torch.as_tensor(p.mask[days])
    rows = []
    for gname, g in {"industry": industry[None].expand_as(union), "kNN correlation": knn, "union (GAT)": union}.items():
        A = (g & m[:, None, :] & m[:, :, None]).float()
        deg = A.sum(2).clamp(min=1)
        for sname, x in sig.items():
            xt = torch.nan_to_num(torch.as_tensor(x)) * m
            nm = ((A @ xt[..., None]).squeeze(-1) / deg).numpy()
            orth = np.full_like(nm, np.nan)
            for d in range(len(days)):
                k = p.mask[days[d]] & np.isfinite(x[d])
                if k.sum() < 20:
                    continue
                a, b = x[d, k] - x[d, k].mean(), nm[d, k] - nm[d, k].mean()
                orth[d, k] = b - (a @ b) / max(a @ a, 1e-12) * a
            full_nm = np.full((len(p.dates), len(tick)), np.nan, np.float32)
            full_or = full_nm.copy()
            full_nm[days], full_or[days] = nm, orth
            ic_nm = ic_series(np.nan_to_num(full_nm), p.y, p.mask, p.dates, days, device="cpu")
            ic_or = ic_series(np.nan_to_num(full_or), p.y, p.mask, p.dates, days, device="cpu")
            t1, t2 = bootstrap_test(ic_nm, n_boot=2000, seed=0), bootstrap_test(ic_or, n_boot=2000, seed=0)
            rows.append({"graph": gname, "signal": sname, "mean_degree": float(deg[m].mean()),
                         "ic_neighbour_mean": t1.estimate, "p": t1.p_value,
                         "ic_incremental": t2.estimate, "p_incremental": t2.p_value})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(JIAHENG_DIR / "results" / "diagnostics" / "neighbour_pretest.csv", index=False)


if __name__ == "__main__":
    main()
