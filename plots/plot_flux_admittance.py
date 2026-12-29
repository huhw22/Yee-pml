"""English version of the physics manuscript's plot_flux_admittance.py."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "cm"})
DARK = "0.16"
GRAY = "0.34"
BLUE = "#23547a"


def arrow(ax, start, end, y, color, style="-"):
    ax.annotate("", xy=(end, y), xytext=(start, y),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.4,
                                linestyle=style, mutation_scale=13))


def main():
    fig, ax = plt.subplots(figsize=(7.6, 2.85), facecolor="white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set(xlim=(-0.32, 2.32), ylim=(-0.56, 1.40))
    ax.axis("off")
    ax.axvspan(1, 2.31, ymin=0.015, ymax=0.99, color="0.965", zorder=-2)
    for low, high in ((0.13, 1.17), (-0.42, -0.17)):
        ax.plot([1, 1], [low, high], color="0.52", lw=0.95, ls="--", zorder=-1)

    for x, label, color in (
        (0.34, r"Vacuum  $Y_\infty$", DARK),
        (1, r"Interface  $x_j$", DARK),
        (1.66, r"Medium  $Y_{\rm R}$", BLUE),
    ):
        ax.text(x, 1.27, label, fontsize=11.5, color=color, ha="center", va="center")

    # Wave directions above the grid. All amplitudes refer to the same node.
    for start, end, y, label, color, style in (
        (-0.12, 0.94, 0.89, r"Incident  $E_{\rm inc}$", DARK, "-"),
        (0.94, -0.12, 0.52, r"Reflected  $E_{\rm ref}$", GRAY, "--"),
        (1.06, 2.12, 0.70, r"Transmitted  $E_j=E_{\rm inc}+E_{\rm ref}$", BLUE, "-"),
    ):
        arrow(ax, start, end, y, color, style)
        ax.text((start + end) / 2, y + 0.055, label, fontsize=11,
                color=color, ha="center", va="bottom")

    # Electric nodes (circles) and staggered magnetic samples (squares).
    ax.plot([-0.16, 2.16], [0.10, 0.10], lw=1, color="0.45")
    for x, label in ((0, r"$E_{j-1}$"), (1, r"$E_j$"), (2, r"$E_{j+1}$")):
        color = BLUE if x == 1 else DARK
        ax.plot(x, 0.10, "o", ms=7.3, color=color, markerfacecolor="white",
                markeredgewidth=1.45, zorder=3)
        ax.text(x, -0.005, label, color=color, ha="center", va="top", fontsize=12)
    for x, label in ((0.5, r"$B_{j-1/2}$"), (1.5, r"$B_{j+1/2}$")):
        ax.plot(x, 0.10, "s", ms=6.3, color=DARK, markerfacecolor="white",
                markeredgewidth=1.2, zorder=3)
        ax.text(x, 0.185, label, color=DARK, ha="center", va="bottom", fontsize=11)

    # Reference directions for the two cell contributions at the shared node.
    arrow(ax, 0.975, 0.67, -0.36, DARK)
    arrow(ax, 1.025, 1.33, -0.36, BLUE)
    ax.text(0.63, -0.36, r"$Q_{\rm L}=-Y_\infty(E_{\rm inc}-E_{\rm ref})$",
            fontsize=12, ha="right", va="center", color=DARK)
    ax.text(1.37, -0.36, r"$Q_{\rm R}=Y_{\rm R}(E_{\rm inc}+E_{\rm ref})$",
            fontsize=12, ha="left", va="center", color=BLUE)

    target = Path(__file__).resolve().parents[1] / "reproduced" / "figures" / ("yee-flux-admittance")
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
