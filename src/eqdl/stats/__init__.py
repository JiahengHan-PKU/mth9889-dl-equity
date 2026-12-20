"""Block-bootstrap inference used for every decision in the project.

Alpha and model changes are judged on the weekly rank IC (weekly blocks). Monetisation changes are judged on daily
strategy returns (daily blocks). See ``eqdl.stats.hypothesis`` for the sidedness rule.
"""
from eqdl.stats.block_length import BlockLengthResult, politis_white_block_length, select_block_length
from eqdl.stats.hypothesis import BootstrapResult, bootstrap_p_value, bootstrap_test, paired_bootstrap_test
from eqdl.stats.indices import stationary_bootstrap_indices
from eqdl.stats.multiple import holm, romano_wolf_test
from eqdl.stats.replicates import bootstrap_replicates
from eqdl.stats.statistics import make_sharpe_stat, mean_stat, resolve_statistic

__all__ = [
    "BlockLengthResult", "BootstrapResult", "bootstrap_p_value", "bootstrap_replicates", "bootstrap_test", "holm",
    "make_sharpe_stat", "mean_stat", "paired_bootstrap_test", "politis_white_block_length", "resolve_statistic",
    "romano_wolf_test", "select_block_length", "stationary_bootstrap_indices",
]
