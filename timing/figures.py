"""Figure of the timing score in each stream."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import streams
from summary import load, main_settings

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"electricity": "Electricity", "weather": "Weather", "airlines": "Airlines", "rialto": "Rialto bridge",
         "insects_abrupt": "Insects, abrupt", "insects_gradual": "Insects, gradual",
         "insects_incremental": "Insects, incremental",
         "insects_incremental_abrupt": "Insects, incremental and abrupt",
         "insects_reoccurring": "Insects, reoccurring"}
SERIES = [("error", 0, "#f47230", "o", "Error detectors, at the alarm"),
          ("error", 1_000, "#257de0", "o", "Error detectors, after 1,000 rows"),
          ("inputs", 0, "#00b894", "D", "Input detectors, at the alarm")]


def main() -> None:
    m = main_settings(load())
    m = m[m["included"]]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    fig, ax = plt.subplots(figsize=(8.4, 6.2), dpi=200)
    order = streams.REAL[::-1]
    for i, stream in enumerate(order):
        for (kind, wait, colour, marker, _), dy in zip(SERIES, (0.24, 0.0, -0.24)):
            v = m[(m["stream"] == stream) & (m["type"] == kind) & (m["wait"] == wait)]["timing_score"].dropna()
            if len(v) == 0:
                continue
            ax.scatter(v, np.full(len(v), i + dy), s=16, color=colour, alpha=0.30, lw=0, marker=marker)
            ax.scatter(v.median(), i + dy, s=95, color=colour, edgecolor="white", lw=1.5, marker=marker, zorder=3)
    for x, name in [(0, "random"), (1, "best possible")]:
        ax.axvline(x, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(x, len(order) - 0.42, name, ha="center", va="bottom", color=MUTED, fontsize=10)
    ax.set_yticks(range(len(order)), [NAMES[s] for s in order])
    ax.set_ylim(-0.55, len(order) - 0.45)
    ax.set_xlim(-1.3, 1.08)
    ax.set_xlabel("Timing score", color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK)
    ax.spines[:].set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker=mk, ms=9, color=c, label=l) for _, _, c, mk, l in SERIES]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=9.5, handletextpad=0.2,
               columnspacing=1.2, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    hidden = (m[m["stream"].isin(streams.REAL)]["timing_score"] < -1.3).sum()
    print("points outside the figure:", hidden)
    fig.savefig(Path(__file__).resolve().parent / "figures" / "timing-score.png", facecolor="white")


if __name__ == "__main__":
    main()
