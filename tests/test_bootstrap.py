"""Tests for eqdl.stats: resampling paths, test size and power, pairing, block length and multiple testing."""
import numpy as np
import pandas as pd
import pytest

from eqdl.stats import (bootstrap_p_value, bootstrap_test, holm, paired_bootstrap_test, romano_wolf_test,
                        select_block_length, stationary_bootstrap_indices, mean_stat)


def ar1(n, phi, rng, mu=0.0):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + mu


def test_indices_are_valid_and_blocks_have_the_right_mean_length():
    """Indices stay in range and consecutive steps continue a block with probability 1 - 1/b."""
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(500, 10.0, 400, rng)
    assert idx.shape == (400, 500) and idx.min() >= 0 and idx.max() < 500
    cont = (np.diff(idx, axis=1) % 500) == 1
    assert abs(cont.mean() - 0.9) < 0.01


def test_iid_bootstrap_when_mean_block_is_one():
    """With b = 1 every step starts a new block, so the path is an i.i.d. draw."""
    idx = stationary_bootstrap_indices(1000, 1.0, 50, np.random.default_rng(1))
    assert abs(((np.diff(idx, axis=1) % 1000) == 1).mean() - 1 / 1000) < 0.002


def test_p_value_conventions():
    """Recentred p-values: symmetric replicates give one-sided p about half the two-sided p."""
    reps = np.random.default_rng(2).normal(0.5, 0.25, 20000)
    two = bootstrap_p_value(0.5, reps, 0.0, "two-sided")
    greater = bootstrap_p_value(0.5, reps, 0.0, "greater")
    less = bootstrap_p_value(0.5, reps, 0.0, "less")
    assert greater == pytest.approx(two / 2, abs=0.005)
    assert less > 0.95


def test_size_under_the_null_for_dependent_data():
    """At a true mean of zero with AR(1) dependence, a 5% two-sided test rejects close to 5% of the time."""
    rng = np.random.default_rng(3)
    rejections = [bootstrap_test(ar1(400, 0.5, rng), n_boot=499, block_length="auto", seed=s).p_value < 0.05
                  for s in range(120)]
    assert 0.0 <= np.mean(rejections) <= 0.12


def test_power_against_a_clear_effect():
    """A mean of 0.4 standard deviations on 500 points is detected."""
    x = np.random.default_rng(4).standard_normal(500) + 0.4
    res = bootstrap_test(x, alternative="greater", n_boot=2000)
    assert res.p_value < 0.01 and res.ci[0] > 0


def test_paired_mean_equals_one_sample_test_on_the_difference():
    """For the mean, resampling both series on the same dates is the same as resampling their difference."""
    rng = np.random.default_rng(5)
    a, b = rng.standard_normal(300), rng.standard_normal(300)
    paired = paired_bootstrap_test(a, b, block_length=5, n_boot=2000, seed=7)
    single = bootstrap_test(a - b, block_length=5, n_boot=2000, seed=7)
    assert paired.estimate == pytest.approx(single.estimate)
    assert paired.p_value == pytest.approx(single.p_value)
    assert np.allclose(paired.replicates, single.replicates)


def test_pairing_aligns_pandas_inputs_and_drops_missing_rows():
    """Series with different indices are aligned and rows with NaN dropped before resampling."""
    idx = pd.date_range("2010-01-01", periods=200, freq="W-FRI")
    a = pd.Series(np.random.default_rng(6).standard_normal(200), idx)
    b = a.shift(1) * 0.5
    res = paired_bootstrap_test(a, b, block_length=3, n_boot=500)
    assert res.n_obs == 199


def test_sharpe_difference_is_detected_between_strongly_correlated_strategies():
    """Two strategies sharing market noise, one with extra drift: pairing detects the small Sharpe gap."""
    rng = np.random.default_rng(8)
    market = rng.standard_normal(3000) * 0.01
    a = market + 0.0006 + rng.standard_normal(3000) * 0.002
    b = market + rng.standard_normal(3000) * 0.002
    res = paired_bootstrap_test(a, b, statistic="sharpe", alternative="greater", periods_per_year=252, n_boot=2000)
    assert res.estimate > 0 and res.p_value < 0.01


def test_block_length_grows_with_serial_dependence():
    """The chosen block is longer for a persistent series than for white noise, and a plateau is found."""
    rng = np.random.default_rng(9)
    white = select_block_length(rng.standard_normal(1000)[:, None], mean_stat, n_boot=500)
    persistent = select_block_length(ar1(1000, 0.8, rng)[:, None], mean_stat, n_boot=500)
    assert persistent.chosen > white.chosen
    assert white.found_plateau


def test_holm_is_monotone_and_never_below_raw():
    """Holm adjusted p-values are at least the raw ones and keep their order."""
    p = np.array([0.01, 0.04, 0.03, 0.20])
    adj = holm(p)
    assert np.all(adj >= p) and np.all(np.diff(adj[np.argsort(p)]) >= 0)
    assert adj[0] == pytest.approx(0.04)


def test_romano_wolf_controls_the_family():
    """A real improvement keeps a small adjusted p-value and pure-noise candidates do not."""
    rng = np.random.default_rng(10)
    n = 600
    base = rng.standard_normal(n) * 0.1 + 0.03
    cands = {"real": pd.Series(base + 0.03 + rng.standard_normal(n) * 0.05)}
    for j in range(5):
        cands[f"noise{j}"] = pd.Series(base + rng.standard_normal(n) * 0.05)
    table = romano_wolf_test(cands, pd.Series(base), n_boot=2000, block_length=2)
    assert table.loc["real", "p_romano_wolf"] < 0.01
    assert (table.drop("real")["p_romano_wolf"] >= table.drop("real")["p_raw"] - 1e-12).all()
    assert (table["p_romano_wolf"] <= table["p_holm"] + 1e-12).all()


def test_analytical_kernel_matches_the_simulated_bootstrap():
    """The Politis-Romano kernel predicts the stationary-bootstrap SE of the mean and of a Sharpe difference."""
    from eqdl.stats.replicates import bootstrap_replicates
    from eqdl.stats.statistics import make_sharpe_stat
    from eqdl.stats.theory import theoretical_se_curve
    rng = np.random.default_rng(11)
    x = ar1(2000, 0.6, rng)[:, None]
    for b in (1, 5, 20):
        sim = bootstrap_replicates(x, mean_stat, b, 4000, seed=b)[:, 0].std()
        assert theoretical_se_curve(x, "mean", [b]).loc[b, "stationary_kernel"] == pytest.approx(sim, rel=0.08)
    market = rng.standard_normal(3000)
    pair = np.column_stack([market + 0.05 + 0.3 * rng.standard_normal(3000), market + 0.3 * rng.standard_normal(3000)])
    sharpe = make_sharpe_stat(252)
    sim = bootstrap_replicates(pair, lambda z: (sharpe(z)[..., 0] - sharpe(z)[..., 1])[..., None], 10, 4000)[:, 0].std()
    assert theoretical_se_curve(pair, "sharpe", [10], 252).loc[10, "stationary_kernel"] == pytest.approx(sim, rel=0.1)
