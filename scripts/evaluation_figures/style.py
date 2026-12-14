"""Small presentation primitives for archived detector outputs."""

from collections import defaultdict
from math import ceil, floor, log10

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

COLORS = ("#174e85", "#a14b10", "#177557", "#86468c", "#8a670a", "#a23752", "#3b7180", "#626534")
SHAPES = ("o", "s", "^", "D", "v", "P", "X", "h")
INK = "#263549"
COINCIDENT = "#475569"
BEST = Line2D([], [], marker="D", color=INK, ls="none", mfc="white", label="Internal best")
THAW = Line2D([], [], color=INK, ls="--", label="First unfrozen epoch")
EQUAL = Line2D([], [], color=COINCIDENT, lw=2.2, ls=(0, (1, 1.4)), label="Exactly coincident segments")


def configure():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
        "text.color": INK, "axes.edgecolor": "#a7b3c2", "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
        "grid.color": "#cbd5e1", "grid.alpha": .55, "axes.axisbelow": True,
        "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Software": "Matplotlib"} if path.suffix == ".png" else {"Date": None, "Creator": "Matplotlib"}
    fig.savefig(path, dpi=145, metadata=metadata)
    plt.close(fig)


def footer(fig, handles, columns=4):
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncols=columns, fontsize=9)


def loss_scale(ax, values):
    finite = [v for v in values if np.isfinite(v)]
    if not finite or min(finite) < 0:
        return
    if min(finite) > 0:
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        if high / low <= 50:
            ticks = [factor * 10**power for power in range(floor(log10(low)), ceil(log10(high)))
                     for factor in (1, 2, 5) if low <= factor * 10**power <= high]
            if len(ticks) < 2:
                ticks = np.geomspace(low, high, 5)[1:-1]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    elif max(finite) > 0:
        positive = min(v for v in finite if v > 0)
        ax.set_yscale("symlog", linthresh=positive)
        ax.set_ylim(0, max(finite)*1.12)
    ax.yaxis.set_minor_formatter(NullFormatter())


def compact_log_ticks(axis, candidates, limits):
    axis.set_major_locator(FixedLocator([tick for tick in candidates if limits[0] <= tick <= limits[1]]))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_locator(NullLocator())


def edge_groups(series):
    """Return repeated exact line segments and their members in original data coordinates."""
    edges = defaultdict(list)
    for name, x, y in series:
        for x0, x1, y0, y1 in zip(x, x[1:], y, y[1:]):
            if np.isfinite(y0) and np.isfinite(y1):
                edges[((x0, y0), (x1, y1))].append(name)
    return {edge: labels for edge, labels in edges.items() if len(labels) > 1}


def mark_coincidence(ax, series):
    repeated = edge_groups(series)
    if repeated:
        # Join adjacent edges with identical membership so the dotted pattern is continuous.
        runs = defaultdict(list)
        for (start, end), labels in sorted(repeated.items()):
            lines = runs[tuple(labels)]
            if lines and lines[-1][-1] == start:
                lines[-1].append(end)
            else:
                lines.append([start, end])
        ax.add_collection(LineCollection(
            [line for lines in runs.values() for line in lines],
            linewidths=2.25, colors=COINCIDENT, linestyles=(0, (1, 1.4)), zorder=5,
        ))
    return repeated


def series_line(ax, x, y, index, **kwargs):
    return ax.plot(x, y, color=COLORS[index % len(COLORS)],
                   ls=("-", "--", "-.", ":")[index // len(COLORS) % 4], **kwargs)[0]
