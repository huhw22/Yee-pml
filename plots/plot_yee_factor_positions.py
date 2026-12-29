"""Draw the same Yee cell with field labels and modal extension factors."""

from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


directory = Path(__file__).resolve().parents[1] / "reproduced" / "figures"
plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "cm"})
components = (
    ("E_x", (0.5, 0, 0), (5, -10), (-23, -15), "left", "top"),
    ("E_y", (0, 0.5, 0), (1, -13), (23, -14), "right", "top"),
    ("E_z", (0, 0, 0.5), (5, 4), (5, 4), "left", "bottom"),
    ("B_x", (0, 0.5, 0.5), (-5, 5), (6, 6), "right", "bottom"),
    ("B_y", (0.5, 0, 0.5), (5, 5), (-5, 6), "left", "bottom"),
    ("B_z", (0.5, 0.5, 0), (0, -6), (0, -6), "center", "top"),
)


def project(point):
    x, y, z = point
    return 1.40 * x - 1.16 * y, -0.48 * x - 0.65 * y + 1.52 * z


def draw_cell(ax, show_factors):
    ax.set(xlim=(-1.67, 1.84), ylim=(-1.23, 1.94), aspect="equal")
    ax.axis("off")
    for start in product((0, 1), repeat=3):
        for direction, coordinate in enumerate(start):
            if coordinate == 1:
                continue
            end = list(start)
            end[direction] = 1
            hidden = all(end)
            ax.plot(*zip(project(start), project(end)), color="0.83" if hidden else "0.49",
                    ls="--" if hidden else "-", lw=0.85, zorder=0)

    for direction, axis_name in enumerate("xyz"):
        start, end = [0, 0, 0], [0, 0, 0]
        start[direction], end[direction] = 1, 1.18
        ax.annotate("", xy=project(end), xytext=project(start),
                    arrowprops=dict(arrowstyle="->", lw=0.85, color="0.32", shrinkA=0, shrinkB=0))
        offset = ((7, -2), (-5, -3), (7, 0))[direction]
        ax.annotate(rf"$\hat{{\mathbf{{{axis_name}}}}}$", xy=project(end),
                    xytext=offset, textcoords="offset points", ha="center", va="center", fontsize=11)

    ax.plot(0, 0, ".", color="0.30", ms=4)
    ax.annotate("$O$", xy=(0, 0), xytext=(-3, 3), textcoords="offset points",
                ha="right", va="bottom", fontsize=9, color="0.30")
    for name, point, field_offset, factor_offset, ha, va in components:
        electric = name.startswith("E")
        color = "#23547a" if electric else "#803e21"
        ax.plot(*project(point), marker="o" if electric else "s", ms=5.3,
                color=color, markerfacecolor=color if electric else "white", zorder=3)
        factors = "".join(("H" if t == 0.5 else "N") + "_" + d for d, t in zip("xyz", point))
        label = factors if show_factors else name
        offset = factor_offset if show_factors else field_offset
        ax.annotate(f"${label}$", xy=project(point),
                    xytext=offset, textcoords="offset points", ha=ha, va=va, color=color,
                    fontsize=11.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.45))


def draw_axis_positions(ax):
    ax.set(xlim=(-0.70, 1.35), ylim=(-0.8, 0.8))
    ax.axis("off")
    ax.text(-0.26, 0, r"Along axis $d$", fontsize=11,
            ha="right", va="center")
    ax.annotate("", xy=(1.14, 0), xytext=(-0.12, 0),
                arrowprops=dict(arrowstyle="->", color="0.4", lw=0.95))
    for x, factor, coordinate in (
        (0, r"N_{d,j-1}", r"j-1"),
        (0.5, r"H_{d,j-1/2}", r"j-\frac{1}{2}"),
        (1, r"N_{d,j}", r"j"),
    ):
        ax.plot((x, x), (-0.095, 0.095), color="0.30", lw=1)
        ax.text(x, 0.16, f"${factor}$",
                ha="center", va="bottom", fontsize=11.5)
        ax.text(x, -0.16, f"${coordinate}$",
                ha="center", va="top", fontsize=10.5)


def main():
    fig = plt.figure(figsize=(8.2, 4.25))
    grid = fig.add_gridspec(2, 2, height_ratios=(4.0, 0.85), left=0.03, right=0.97,
                            bottom=0.035, top=0.90, wspace=0.09, hspace=0.06)
    for column, title in enumerate(("Field components", "Spatial extension factors")):
        ax = fig.add_subplot(grid[0, column])
        draw_cell(ax, show_factors=bool(column))
        ax.set_title(title, fontsize=12, pad=3)
    draw_axis_positions(fig.add_subplot(grid[1, :]))
    fig.savefig(directory / "yee-factor-positions.pdf", facecolor="white")
    fig.savefig(directory / "yee-factor-positions.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
