"""Draw the five numerical panels for Section 5 from CSV files.

Run with python reproduce.py figures. PDF files are for
LaTeX and PNGs are individual previews. No compositing is done here.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np


HERE = Path(__file__).resolve().parents[1] / "reproduced" / "figures"
TABLES = HERE.parent / "tables"
BLUE, DARK, GRAY = "#1a5079", "#353535", "#737373"
INK, SHADE = "#242424", "#efefef"
ENTRANCE, EXIT = 35.05, 41.50  # In units of h, including both fringe regions.
ERROR = r"Near-wall error $\varepsilon_\Omega(n)$"


def read_table(name):
    return np.genfromtxt(TABLES / name, names=True, delimiter=",")


def axes(xlabel, ylabel, *, wide=False):
    # The two upper panels each use 0.49 of the line width in LaTeX.
    # Keep the same printed font sizes and margins in the full-width panel.
    width, height = (5.4 / 0.49, 3.65) if wide else (5.4, 3.15)
    fig, ax = plt.subplots(figsize=(width, height))
    sx, sy = 5.4 / width, 3.15 / height
    fig.subplots_adjust(left=0.175 * sx, bottom=0.19 * sy,
                        top=1 - 0.055 * sy, right=1 - 0.04 * sx)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dedede", linewidth=0.55)
    ax.tick_params(length=3, width=0.7)
    return ax


def save(ax, name):
    stem = HERE / ("yee-bench-" + name)
    ax.figure.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    ax.figure.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(ax.figure)


def log_scale(ax, limits, exponents):
    ax.set_yscale("log")
    ax.set_ylim(limits)
    ax.set_yticks([10.0**p for p in exponents])
    ax.yaxis.set_minor_locator(NullLocator())


def time_axis(data, limits, exponents, interval, *, wide=False):
    ax = axes(r"Time step $n$", ERROR, wide=wide)
    end = int(data["step"][-1])
    ax.set(xlim=(0, end), xticks=np.arange(0, end + 1, interval))
    log_scale(ax, limits, exponents)
    return ax


def trace(ax, data, column, label, color, style):
    # A zero error has no logarithm. Leave it out rather than impose a floor.
    values = np.ma.masked_equal(data[column], 0)
    ax.plot(data["step"], values, color=color, ls=style, label=label,
            lw=1.8 if column == "matched" else 1.4)


def pulse():
    data = read_table("5.1-wave.csv")
    ax = time_axis(data, (1e-11, 1.5e-3), range(-11, -2, 2), 40)
    ax.axvspan(0, 36, color=SHADE, lw=0, zorder=0)
    trace(ax, data, "matched", "Matched layer", BLUE, "-")
    trace(ax, data, "cpml_default", "CFS-CPML", DARK, "--")
    ax.legend(loc="lower right")
    save(ax, "spherical-wave")


def stationary_charge():
    data = read_table("5.2-static.csv")
    ax = time_axis(data, (1e-16, 1), range(-16, 1, 4), 20)
    trace(ax, data, "matched", "Matched layer", BLUE, "-")
    trace(ax, data, "cpml", "CFS-CPML", DARK, "--")
    ax.legend(loc="center right")
    save(ax, "static-hold")


def bunch_error(paths):
    data = read_table("5.3-bunch.csv")
    ax = time_axis(data, (1e-14, 1), range(-14, 1, 2), 40, wide=True)
    inside = paths["step"][(paths["x_h"] > ENTRANCE) & (paths["x_h"] < EXIT)]
    ax.axvspan(inside.min(), inside.max(), color=SHADE, lw=0, zorder=0)
    trace(ax, data, "matched", "Matched layer", BLUE, "-")
    trace(ax, data, "cpml_zero_memory", "CFS-CPML", DARK, "--")
    ax.legend(loc="lower right")
    save(ax, "multi-error")


def thickness_axis(data, ylabel):
    ax = axes(r"Layer thickness $L$ (cells)", ylabel)
    ax.set(xticks=data["L"], xlim=(3.6, 14.4))
    return ax


def thickness_error():
    data = read_table("5.4-layers.csv")
    ax = thickness_axis(data, r"Peak near-wall error $\delta_\Omega$")
    log_scale(ax, (1e-5, 1.6e-2), range(-5, -1))
    ax.plot(data["L"], data["entry_peak"], "o-", color=BLUE, label="Magnetic deflection")
    ax.plot(data["L"], data["drift_peak"], "s--", color=DARK, label="Free drift",
            mfc="white", lw=1.4)
    ax.legend(loc="upper right")
    save(ax, "scaling-error")


def thickness_cost():
    data = read_table("5.4-cost.csv")
    ax = thickness_axis(data, "Ratio to CFS-CPML")
    ax.set(ylim=(1, 1.66), yticks=np.arange(1.0, 1.61, 0.1))
    ax.plot(data["L"], data["ops_ratio"], "D--", color=DARK, label="Operation count",
            mfc="white", lw=1.4)
    ax.plot(data["L"], data["time_ratio"], "o-", color=BLUE, label="Time per step")
    ax.plot(data["L"], data["memory_ratio"], "s-.", color=GRAY, label="Storage",
            mfc="white", lw=1.4)
    ax.legend(loc="upper left")
    save(ax, "scaling-cost")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 12.5, "mathtext.fontset": "cm",
        "axes.spines.right": False, "axes.spines.top": False,
        "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "legend.framealpha": 1, "legend.fontsize": 10,
        "legend.edgecolor": "none", "legend.fancybox": False, "legend.borderpad": 0.3,
        "lines.linewidth": 1.7, "lines.markersize": 5, "path.simplify": False,
    })
    pulse()
    stationary_charge()
    trajectories = read_table("5.3-trajectories.csv")
    bunch_error(trajectories)
    thickness_error()
    thickness_cost()
