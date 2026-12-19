"""Canonical project paths, and access to Hao's modules and cached results without copying them."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
HAO_DIR = ROOT / "researchers" / "hao"
HAO_RESULTS = HAO_DIR / "cache" / "results"
JIAHENG_DIR = ROOT / "researchers" / "jiaheng"


def use_hao_modules() -> Path:
    """Put Hao's directory on ``sys.path`` so his flat modules import unchanged.

    Hao's code uses flat imports (``import factors``, ``from reference.cross_sectional_model import ...``),
    so his directory itself must be on the path rather than being imported as a package.

    Returns:
        The path that was added, i.e. ``researchers/hao``.

    Example:
        >>> from eqdl.paths import use_hao_modules, HAO_RESULTS
        >>> use_hao_modules()
        >>> import models as hao_models          # Hao's AlphaNet, WPCC loss, trainer
        >>> scores = pd.read_parquet(HAO_RESULTS / "DL_full_scores.parquet")
    """
    path = str(HAO_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return HAO_DIR
