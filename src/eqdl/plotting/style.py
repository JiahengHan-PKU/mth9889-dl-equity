"""Figure style shared by the notebook and the slides: clean, paper-like, high resolution."""
from pathlib import Path
from typing import Iterable, Union

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito palette: distinguishable under colour-vision deficiency and in grey-scale print.
PALETTE = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
           "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000", "grey": "#7F7F7F"}
CYCLE = [PALETTE[c] for c in ("blue", "orange", "green", "red", "purple", "sky", "black")]


def set_style(font_size: float = 10.0) -> None:
    """Apply the project style to matplotlib (serif STIX text and math, light grid, no top or right spine)."""
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": font_size, "axes.titlesize": font_size + 1, "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1, "ytick.labelsize": font_size - 1, "legend.fontsize": font_size - 1,
        "axes.titleweight": "regular", "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "axes.grid": True, "grid.linewidth": 0.5, "grid.alpha": 0.35,
        "axes.prop_cycle": mpl.cycler(color=CYCLE), "lines.linewidth": 1.5,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": False, "figure.dpi": 150, "figure.constrained_layout.use": True,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    try:                                     # notebooks: embed figures as vector SVG instead of 150-dpi PNG
        from IPython import get_ipython
        if get_ipython() is not None:
            from matplotlib_inline.backend_inline import set_matplotlib_formats
            set_matplotlib_formats("svg")
    except ImportError:
        pass


def save_figure(fig: plt.Figure, path: Union[str, Path], formats: Iterable[str] = ("pdf", "png")) -> list:
    """Save a figure as vector PDF (for slides) and 600-dpi PNG (for the notebook and previews).

    Args:
        fig: The figure.
        path: Target path without or with extension; the extension is replaced by each format.
        formats: File formats to write.

    Returns:
        The written paths.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = path.with_suffix(f".{fmt}")
        fig.savefig(p)
        out.append(p)
    return out
