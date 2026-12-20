"""Parallel drivers: a pool of GPU worker processes, the annual walk-forward of a deep model, and Optuna tuning on
the pre-development folds.

Every worker process loads the panel once onto the GPU. A task trains one (fold, seed) and returns its scores, so
folds, seeds and Optuna trials all run concurrently.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from typing import Dict, List, Optional

import numpy as np

_DATA = None


def _init(need_adj: bool):
    global _DATA
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from eqdl.alpha import build_alpha_panel
    from eqdl.dl.data import build_day_data, correlation_graph
    p = build_alpha_panel()
    _DATA = build_day_data(p)
    if need_adj:
        _DATA.adj = correlation_graph(p)


def _task(ncfg: dict, tcfg: dict, cols, train_days, pred_days, val_days, seed):
    from eqdl.dl.models import NetConfig
    from eqdl.dl.train import TrainConfig, fit_predict
    _DATA.set_columns(np.asarray(cols))
    nc = NetConfig(**ncfg)
    nc.n_features = len(cols)
    if not tcfg.get("target_file"):
        return fit_predict(_DATA, nc, TrainConfig(**tcfg), train_days, pred_days, val_days, seed)
    import torch
    y_old = _DATA.y_z
    _DATA.y_z = torch.as_tensor(np.load(tcfg["target_file"]), device=y_old.device)
    try:
        return fit_predict(_DATA, nc, TrainConfig(**tcfg), train_days, pred_days, val_days, seed)
    finally:
        _DATA.y_z = y_old


def _fold_tcfg(tcfg, year: int) -> dict:
    t = asdict(tcfg)
    if t.get("target_file"):
        t["target_file"] = t["target_file"].format(year=year)
    return t


def make_pool(workers: int = 12, need_adj: bool = False) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init,
                               initargs=(need_adj,))


def universe_index(panel):
    """[T, 100] stock positions and validity of each day's universe, as used by ``DayData``."""
    m = panel.mask
    order = np.argsort(~m, axis=1, kind="stable")[:, :100]
    valid = np.take_along_axis(m, order, 1)
    return order, valid


def walk_forward_dl(pool, panel, ncfg, tcfg, folds, cols_by_year: Dict[int, np.ndarray], seeds=(0, 1, 2, 3, 4)):
    """Out-of-sample scores [T, N] averaged over seeds, one refit per fold. Also returns the parameter count."""
    T, N = panel.mask.shape
    order, valid = universe_index(panel)
    jobs = {}
    for k, f in enumerate(folds):
        for s in seeds:
            jobs[(k, s)] = pool.submit(_task, asdict(ncfg), _fold_tcfg(tcfg, f.year), cols_by_year[f.year], f.train,
                                            f.test, None, s)
    out = np.full((T, N), np.nan, dtype=np.float32)
    n_par = None
    for k, f in enumerate(folds):
        res = [jobs[(k, s)].result() for s in seeds]
        n_par = res[0]["n_params"]
        sc = np.mean([r["scores"] for r in res], 0)                       # [D, 100]
        for i, d in enumerate(f.test):
            v = valid[d]
            out[d, order[d][v]] = sc[i][v]
    return out, n_par


def evaluate_trial(pool, ncfg, tcfg, tune_folds, cols_by_year, seeds=(0, 1)):
    """Mean validation IC curve over tuning folds and seeds. Returns (best value, best epoch, curve)."""
    jobs = []
    for f in tune_folds:
        for s in seeds:
            jobs.append(pool.submit(_task, asdict(ncfg), _fold_tcfg(tcfg, f.year), cols_by_year[f.year], f.train, None,
                                    f.val, s))
    curves = [np.nanmean(j.result()["val_ic"], axis=1) for j in jobs]        # [epochs] each
    curve = np.mean(curves, 0)
    best = int(np.argmax(curve))
    return float(curve[best]), best + 1, curve


def tune(pool, family: str, space_fn, base_ncfg, base_tcfg, tune_folds, cols_by_year, n_trials: int = 20,
         timeout: float = 900, n_parallel: int = 3, seed: int = 0):
    """Optuna TPE over ``space_fn(trial) -> (ncfg_updates, tcfg_updates)``. Epochs are fixed at the best epoch
    of the averaged validation curve of the best trial."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        nu, tu = space_fn(trial)
        nc, tc = replace(base_ncfg, **nu), replace(base_tcfg, **tu)
        val, ep, curve = evaluate_trial(pool, nc, tc, tune_folds, cols_by_year)
        trial.set_user_attr("best_epoch", ep)
        trial.set_user_attr("curve", [float(c) for c in curve])
        return val

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name=family)
    study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=n_parallel)
    best = study.best_trial
    nu, tu = space_fn(optuna.trial.FixedTrial(best.params))
    nc = replace(base_ncfg, **nu)
    tc = replace(base_tcfg, **dict(tu, epochs=best.user_attrs["best_epoch"]))
    return nc, tc, study
