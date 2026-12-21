"""Template for a deck figure: drawn at its final size (half slide width) with the deck style."""
import numpy as np
import matplotlib.pyplot as plt
from deckstyle import GRAY, LIGHT, MM, NAVY, ORANGE, save

x = np.arange(1, 11)
y, lo, hi = 1 / np.sqrt(x), 1 / np.sqrt(x) - 0.1, 1 / np.sqrt(x) + 0.1
fig, ax = plt.subplots(figsize=(66 * MM, 38 * MM), layout="constrained")
ax.fill_between(x, lo, hi, color=LIGHT, lw=0, label="95% interval")
ax.plot(x, y, color=NAVY, marker="o", ms=2.5, label="Median")
ax.axhline(0, color=GRAY, lw=0.5, ls="--")
ax.set_xlabel(r"Day $k$ after the trade")
ax.set_ylabel(r"Rank IC ($\times 10^{-2}$)")
ax.legend(loc="upper right")
save(fig, "fig_example")
