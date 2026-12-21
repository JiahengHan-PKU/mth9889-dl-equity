"""Shared style of every figure in the deck. Vector PDF, STIX Two text (same face as the slides),
STIX math, drawn at final size so that font sizes on the slide are the ones set here."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = Path(__file__).resolve().parent
for f in (HERE.parent / "fonts").glob("*.otf"):
    fm.fontManager.addfont(str(f))
NAVY, ORANGE, GRAY, LIGHT = "#14284B", "#C8580B", "#5F6672", "#C9CDD4"
MM = 1 / 25.4
mpl.rcParams.update({"font.family": "STIX Two Text", "mathtext.fontset": "stix", "font.size": 7.5,
    "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlelocation": "left",
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1,
    "pdf.fonttype": 3, "axes.axisbelow": True})
def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf"); plt.close(fig)
