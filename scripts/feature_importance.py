"""Feature importance of the adopted deep alpha (small MLP and MLP-1024, factor set S2, 8-year window).

Each annual refit of the development walk-forward (2006-2015, 5 seeds) is retrained exactly as in ``run_dl.py`` and
evaluated on its own out-of-sample year: the drop in mean daily rank IC when one feature is permuted across the
day's stocks (permutation importance, Breiman 2001), and the mean absolute gradient of the score with respect to
the feature (saliency). Features enter S2 in some years only, so the importance of a feature is averaged over the
years in which it was used, weighted by test days, and the number of years is reported.

Outputs: ``results/diagnostics/feature_importance.csv`` (per feature), ``feature_importance_family.csv`` (summed
by Hao's factor family) and ``figures/overnight/fig_feature_importance``.

    python feature_importance.py
"""
import argparse
import json
from dataclasses import asdict, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eqdl.alpha import annual_folds, build_alpha_panel
from eqdl.dl.models import NetConfig
from eqdl.dl.runner import _task, make_pool
from eqdl.dl.train import TrainConfig
from eqdl.paths import JIAHENG_DIR
from eqdl.plotting import save_figure, set_style
from run_dl import DEV, cols_by_year

RES = JIAHENG_DIR / "results"
MODELS = {"MLP (small)": "A_mlp_S2", "MLP-1024": "cap_mlp_h1024"}
SEEDS = range(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="label=base_json pairs (default: the adopted MLPs)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="number of seeds per fold")
    ap.add_argument("--tag", default="", help="suffix of the output files; no figure when set")
    args = ap.parse_args()
    models = dict(m.split("=") for m in args.models) if args.models else MODELS
    p = build_alpha_panel()
    cols = cols_by_year(RES / "factors" / "sets.json", "S2", p.names)
    folds = annual_folds(p.dates, DEV[0], DEV[1], train_years=8)
    pool = make_pool(args.workers)
    rows = []
    for label, base in models.items():
        b = json.load(open(RES / "dl" / f"{base}.json"))
        nc, tc = NetConfig(**b["net"]), replace(TrainConfig(**b["train"]), importance=True)
        jobs = [(f, s, pool.submit(_task, asdict(nc), asdict(tc), cols[f.year], f.train, f.test, None, s))
                for f in folds for s in range(args.seeds)]
        for f, s, j in jobs:
            imp = j.result()["importance"]
            for k, c in enumerate(cols[f.year]):
                rows.append({"model": label, "year": f.year, "seed": s, "feature": p.names[c],
                             "family": p.source[c], "days": len(f.test), "ic_base": imp["ic_base"],
                             "ic_drop": imp["ic_base"] - imp["ic_perm"][k], "grad": imp["grad"][k],
                             "attn": np.nan if imp.get("attn") is None else imp["attn"][k] / imp["attn"].sum()})
        print(label, "done", flush=True)
    pool.shutdown()
    df = pd.DataFrame(rows)
    df.to_parquet(RES / "diagnostics" / f"feature_importance_raw{args.tag}.parquet")
    per_year = df.groupby(["model", "feature", "family", "year"]).agg(ic_drop=("ic_drop", "mean"),
                                                                       grad=("grad", "mean"), attn=("attn", "mean"),
                                                                       days=("days", "first"))
    per_year = per_year.reset_index()
    agg = per_year.groupby(["model", "feature", "family"]).apply(
        lambda g: pd.Series({"ic_drop": np.average(g.ic_drop, weights=g.days),
                             "ic_drop_total": (g.ic_drop * g.days).sum() / sum(len(f.test) for f in folds),
                             "grad": np.average(g.grad, weights=g.days),
                             "attn": np.average(g.attn, weights=g.days), "years_used": len(g)}),
        include_groups=False).reset_index()
    agg = agg.sort_values(["model", "ic_drop_total"], ascending=[True, False])
    agg.to_csv(RES / "diagnostics" / f"feature_importance{args.tag}.csv", index=False)
    fam = agg.groupby(["model", "family"])[["ic_drop_total"]].sum().reset_index().sort_values(
        ["model", "ic_drop_total"], ascending=[True, False])
    fam.to_csv(RES / "diagnostics" / f"feature_importance_family{args.tag}.csv", index=False)
    for m in models:
        print(agg[agg.model == m].head(15).round(4).to_string(index=False))
        print(fam[fam.model == m].head(10).round(4).to_string(index=False))
    if not args.tag:
        plot(agg, fam)


def plot(agg, fam):
    set_style()
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]})
    a = agg[agg.model == "MLP (small)"].head(15).iloc[::-1]
    b = agg[agg.model == "MLP-1024"].set_index("feature").reindex(a.feature)
    y = np.arange(len(a))
    axs[0].barh(y + 0.2, a.ic_drop_total * 100, 0.4, color="#4c72b0", label="MLP (small)")
    axs[0].barh(y - 0.2, b.ic_drop_total.fillna(0) * 100, 0.4, color="#dd8452", label="MLP-1024")
    axs[0].set_yticks(y, a.feature, fontsize=6.5)
    axs[0].set_xlabel("IC drop when permuted (%)")
    axs[0].set_title("(a) Permutation importance, top 15")
    axs[0].legend(fontsize=6.5, loc="lower right")
    g = agg[agg.model == "MLP (small)"]
    axs[1].scatter(g.grad, g.ic_drop_total * 100, s=8, color="#4c72b0")
    axs[1].set_xlabel("Mean |d score / d feature|")
    axs[1].set_ylabel("IC drop when permuted (%)")
    axs[1].set_title("(b) Gradient against permutation")
    f = fam[fam.model == "MLP (small)"].head(10).iloc[::-1]
    axs[2].barh(np.arange(len(f)), f.ic_drop_total * 100, color="#4c72b0")
    axs[2].set_yticks(np.arange(len(f)), f.family, fontsize=6.5)
    axs[2].set_xlabel("Summed IC drop (%)")
    axs[2].set_title("(c) By factor family, small MLP")
    for ax in axs[[0, 2]]:
        ax.axvline(0, color="k", lw=0.6)
    save_figure(fig, JIAHENG_DIR / "figures" / "overnight" / "fig_feature_importance")


if __name__ == "__main__":
    main()
