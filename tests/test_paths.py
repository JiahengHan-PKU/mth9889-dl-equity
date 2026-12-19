"""Tests for eqdl.paths: project paths resolve and Hao's modules are reachable."""
import sys

from eqdl import paths


def test_layout_exists():
    """The canonical directories exist relative to the repository root."""
    for p in (paths.DATA_RAW, paths.HAO_DIR, paths.HAO_RESULTS, paths.JIAHENG_DIR):
        assert p.is_dir(), p


def test_use_hao_modules_is_idempotent():
    """Adding Hao's directory twice leaves exactly one entry on sys.path."""
    paths.use_hao_modules()
    paths.use_hao_modules()
    assert sys.path.count(str(paths.HAO_DIR)) == 1
