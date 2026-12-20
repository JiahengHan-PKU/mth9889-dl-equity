"""Equal-weight blend of score files: each day's scores are z-scored inside the universe, then averaged.

    python combine_scores.py --out ens_ridge_mlp --ids bench_ridge_S2 A_mlp_S2
"""
import argparse

import numpy as np

from eqdl.alpha import build_alpha_panel, ic_series
from eqdl.paths import JIAHENG_DIR

RES = JIAHENG_DIR / "results" / "dl"


def cs_z(s: np.ndarray, mask: np.ndarray) -> np.ndarray:
    s = np.where(mask, s, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s - np.nanmean(s, 1, keepdims=True)) / np.nanstd(s, 1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    args = ap.parse_args()
    p = build_alpha_panel()
    zs = [cs_z(np.load(RES / f"scores_{i}.npy"), p.mask) for i in args.ids]
    sc = np.nanmean(np.stack(zs), 0).astype(np.float32)
    days = np.flatnonzero(np.isfinite(sc).any(1))
    ic = ic_series(np.nan_to_num(sc), p.y, p.mask, p.dates, days, device="cpu")
    np.save(RES / f"scores_{args.out}.npy", sc)
    ic.to_frame("ic").to_parquet(RES / f"ic_{args.out}.parquet")
    print(args.out, "IC %.4f over %d days" % (ic.mean(), len(ic)))


if __name__ == "__main__":
    main()
