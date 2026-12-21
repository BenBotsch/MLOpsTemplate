"""Draw the README banner in a light and a dark version.

Run from the repository root:

    uv run --no-project --with figurekit==1.7.0 python docs/readme/banner.py
"""

from pathlib import Path

import figkit
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

TITLE = "MLOps Template"
SUBTITLE = "Describe one prediction problem, keep the lifecycle around it"
STEPS = (
    ("Describe", "one module,\none schema"),
    ("Train", "tracked runs,\none champion"),
    ("Export", "one bundle\nwith its hash"),
    ("Serve", "strict API,\nPrometheus"),
    ("Watch", "input drift,\nreal outcomes"),
)
# FigureKit pads the drawing to its web width, so the data units here are inches.
WIDTH = figkit.WEB_WIDTH - 0.32
HEIGHT = 2.1
GAP = 0.12


def banner(theme: figkit.Theme) -> Figure:
    """Return the banner drawn with the colours of one theme."""
    figure = plt.figure(figsize=(WIDTH, HEIGHT))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    axes.axis("off")
    axes.text(0.02, 1.88, TITLE, fontsize=23, fontweight="bold", color=theme.ink, va="center")
    axes.text(0.02, 1.52, SUBTITLE, fontsize=11, color=theme.secondary, va="center")
    width = (WIDTH - (len(STEPS) - 1) * GAP) / len(STEPS)
    for index, (name, detail) in enumerate(STEPS):
        left = index * (width + GAP)
        box = FancyBboxPatch(
            (left, 0.02),
            width,
            1.18,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="none",
            edgecolor=theme.axis,
            linewidth=1,
            clip_on=False,
        )
        axes.add_patch(box)
        x = left + 0.11
        axes.text(x, 1.03, str(index + 1), fontsize=9, color=theme.series[0], va="center")
        axes.text(x, 0.76, name, fontsize=11.5, fontweight="bold", color=theme.ink, va="center")
        axes.text(x, 0.36, detail, fontsize=8.5, color=theme.secondary, va="center")
    return figure


if __name__ == "__main__":
    figkit.render(Path(__file__).parent, "banner", banner, outputs=(figkit.SVG,))
