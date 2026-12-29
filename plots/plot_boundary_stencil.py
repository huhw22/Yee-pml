"""Draw the two Yee updates at a right-hand boundary."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "cm"})


def draw_update(ax, y, name, center, inputs, output):
    ax.text(-1.60, y, name, va="center", fontsize=12)
    for x, symbol, marker in inputs:
        direction = 1 if center > x else -1
        ax.annotate("", xy=(center - direction * 0.045, y),
                    xytext=(x + direction * 0.045, y),
                    arrowprops=dict(arrowstyle="->", linewidth=1.1, color="0.25"))
        ax.plot(x, y, marker=marker, color="0.18", markerfacecolor="white",
                markersize=7, zorder=3)
        ax.text(x, y + 0.13, symbol, ha="center", va="bottom", fontsize=13)
    symbol, marker = output
    ax.plot(center, y, marker=marker, markersize=8, color="#23547a", zorder=3)
    ax.text(center, y - 0.14, symbol, ha="center", va="top",
            fontsize=13, color="#23547a")


def main():
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.97, bottom=0.04)
    ax.set(xlim=(-1.62, 0.81), ylim=(-0.43, 1.75))
    ax.axis("off")
    ax.axvspan(0, 0.81, color="0.965", zorder=-2)
    for low, high in [(-0.11, -0.02), (0.28, 1.17), (1.43, 1.47)]:
        ax.plot([0, 0], [low, high], color="0.57", linewidth=0.9,
                linestyle="--", zorder=-1)
    ax.text(0, 1.48, r"$\Gamma:\ x=Ih$", ha="center", va="bottom", fontsize=12)

    draw_update(ax, 1.10, r"1. Update $B_z$", -0.5,
                [(-1, r"$E_y^{n}$", "o"), (0, r"$E_y^{n}$", "o")],
                (r"$B_z^{n+1/2}$", "s"))
    draw_update(ax, 0.35, r"2. Update $E_y$", 0,
                [(-0.5, r"$B_z^{n+1/2}$", "s"), (0.5, r"$B_z^{n+1/2}$", "s")],
                (r"$E_y^{n+1}$", "o"))

    axis_y = -0.12
    ax.annotate("", xy=(0.69, axis_y), xytext=(-1.20, axis_y),
                arrowprops=dict(arrowstyle="->", linewidth=0.9, color="0.35"))
    ticks = [(-1, r"$I-1$"), (-0.5, r"$I-\frac{1}{2}$"),
             (0, r"$I$"), (0.5, r"$I+\frac{1}{2}$")]
    for x, label in ticks:
        ax.plot([x, x], [axis_y - 0.025, axis_y + 0.025], color="0.35", linewidth=1)
        ax.text(x, axis_y - 0.055, label, ha="center", va="top", fontsize=11)
    ax.text(0.71, axis_y, r"$x/h$", ha="left", va="center", fontsize=11)
    target = Path(__file__).resolve().parents[1] / "reproduced" / "figures" / ("yee-boundary-stencil")
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
