"""Positive and negative controls of the look-ahead checks: an injected leak must be caught, clean signals pass."""
import numpy as np
import pandas as pd

from eqdl.evaluation import daily_rank_ic
from eqdl.leakage import delay_profile, first_step_test, ic_term_structure, truncation_test


def market(T=1500, N=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2003-01-01", periods=T)
    cols = [f"S{i}" for i in range(N)]
    resid = pd.DataFrame(rng.normal(0, 0.01, (T, N)), dates, cols)
    label = resid.rolling(5).sum().shift(-6)                     # days t+2..t+6
    universe = pd.DataFrame(True, dates, cols)
    return resid, label, universe, rng


def test_truncation_passes_a_causal_feature_and_catches_a_leaky_one():
    """A trailing mean passes. The same feature computed with tomorrow's data fails on every cut."""
    resid, _, _, _ = market(T=400, N=10)
    cuts = resid.index[[150, 250, 350]]
    ok = truncation_test(lambda r: r.rolling(20).mean(), {"r": resid}, cuts)
    bad = truncation_test(lambda r: r.shift(-1).rolling(20).mean(), {"r": resid}, cuts)
    assert ok["passed"].all() and not bad["passed"].any()


def test_truncation_accepts_a_label_within_its_declared_lead():
    """A forward label with lag 1 and horizon 5 passes with lead = 6 and fails with lead = 5."""
    resid, _, _, _ = market(T=400, N=10)
    fn = lambda r: r.rolling(5).sum().shift(-6)
    cuts = resid.index[[200, 300]]
    assert truncation_test(fn, {"r": resid}, cuts, lead=6)["passed"].all()
    assert not truncation_test(fn, {"r": resid}, cuts, lead=5)["passed"].any()


def test_ic_term_structure_flags_a_leak_into_one_future_day():
    """A signal that contains day t+3 shows a significant IC spike exactly at k = 3 and nowhere else ahead."""
    resid, _, universe, rng = market()
    leak = resid.shift(-3) + pd.DataFrame(rng.normal(0, 0.05, resid.shape), resid.index, resid.columns)
    ts = ic_term_structure(leak, resid, universe, offsets=range(-2, 7))
    assert ts.loc[3, "p_value"] < 0.001 and ts.loc[3, "mean_ic"] > 0.1
    assert (ts.drop(3)["mean_ic"].abs() < 0.02).all()


def test_clean_signal_has_no_future_spike():
    """A trailing-return signal correlates with past days only."""
    resid, _, universe, _ = market()
    clean = -resid.rolling(5).sum()
    ts = ic_term_structure(clean, resid, universe, offsets=range(-3, 7))
    assert ts.loc[0, "mean_ic"] < -0.3
    assert (ts.loc[1:, "mean_ic"].abs() < 0.02).all()


def test_first_step_cliff_catches_a_label_leak_but_not_a_slow_genuine_signal():
    """Leaked label: losing one day of freshness destroys the IC (cliff). Persistent signal: smooth decay."""
    resid, label, universe, rng = market()
    noise = pd.DataFrame(rng.normal(0, 1, resid.shape), resid.index, resid.columns)
    leak = label * 3 + noise * 0.03
    assert first_step_test(delay_profile(leak, label, universe), n_boot=2000).p_value < 0.01
    alpha = pd.DataFrame(rng.normal(0, 0.002, (1, resid.shape[1])).repeat(len(resid), 0), resid.index, resid.columns)
    slow_label = label + alpha * 5
    persistent = alpha + noise * 0.002
    res = first_step_test(delay_profile(persistent, slow_label, universe), n_boot=2000)
    assert res.p_value > 0.05


def test_pure_noise_signal_has_ic_within_bootstrap_noise():
    """Negative control: a random signal has a mean IC whose 95% interval covers zero."""
    from eqdl.stats import bootstrap_test
    resid, label, universe, rng = market()
    noise = pd.DataFrame(rng.normal(size=resid.shape), resid.index, resid.columns)
    res = bootstrap_test(daily_rank_ic(noise, label, universe).dropna(), n_boot=2000)
    assert res.ci[0] < 0 < res.ci[1]
