"""Shared style and paths for the four paper figures (IEEE two-column: full width 7.16 in, 7 pt text)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).parent
FINAL = HERE.parent.parent
TEAL, AMBER, GREY, INK, BLUE, GREEN, RED = "#1B8FA0", "#D9731A", "#7C8C94", "#14262F", "#1f77b4", "#2ca02c", "#c0392b"
W = 7.16

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})


def panel_label(ax, text, dx=-0.30, dy=1.10):
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(HERE / f"{name}.png", dpi=220, bbox_inches="tight")
    print("saved", name)
