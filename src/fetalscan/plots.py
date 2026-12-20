"""Shared look for the report charts (matplotlib, static PNGs).

Thin marks, hairline grid, text in text inks (never in the series colour), one series colour, a
one-hue blue ramp for magnitudes and a dashed grey reference line, following the reference chart
palette (blue series #257de0; sequential blue #cce3fd -> #0e3d7e).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
SEQUENTIAL = [
    "#f4f9ff",
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
]
BLUES = LinearSegmentedColormap.from_list("fetal_blues", SEQUENTIAL)


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "legend.frameon": False,
        }
    )


def reference_line(ax, value: float, label: str, horizontal: bool = True) -> None:
    kw = {"color": INK_2, "linewidth": 1.5, "linestyle": (0, (6, 4)), "zorder": 1}
    if horizontal:
        ax.axhline(value, **kw)
        ax.annotate(
            label,
            (1.0, value),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            color=INK_2,
            fontsize=9,
        )
    else:
        ax.axvline(value, **kw)
        ax.annotate(
            label,
            (value, 1.0),
            xycoords=("data", "axes fraction"),
            ha="left",
            va="top",
            color=INK_2,
            fontsize=9,
            rotation=90,
        )
