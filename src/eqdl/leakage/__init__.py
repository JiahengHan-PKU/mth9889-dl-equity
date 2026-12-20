"""Systematic look-ahead checks for features, models and the whole pipeline.

* ``truncation_test``: deterministic, scramble the future and require identical past outputs.
* ``ic_term_structure`` and ``delay_profile`` with ``first_step_test``: statistical fingerprints of a leak in any
  signal.
* Positive and negative controls live in ``tests/test_leakage.py``: an injected leak must be caught and noise must
  pass.
"""
from eqdl.leakage.timing import delay_profile, first_step_test, ic_term_structure
from eqdl.leakage.truncation import truncation_test

__all__ = ["delay_profile", "first_step_test", "ic_term_structure", "truncation_test"]
