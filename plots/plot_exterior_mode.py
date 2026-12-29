"""Draw the tangential mode and its normal and temporal shifts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


directory = Path(__file__).resolve().parents[1] / "reproduced" / "figures"
plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "cm"})
blue = "#23547a"


def draw_plane(ax):
    ax.set(xlim=(-0.45, 3.28), ylim=(-0.43, 2.40), aspect="equal")
    ax.axis("off")
    ax.set_title(r"Tangential mode on $\Gamma$", fontsize=12, pad=10)

    plane = Rectangle((0, 0), 2.8, 1.95, facecolor="0.975", edgecolor="0.6", lw=0.7)
    ax.add_patch(plane)
    # Each line has y + 0.65 z = constant in the boundary plane.
    for phase in (0.36, 0.98, 1.60, 2.22, 2.84, 3.46):
        line, = ax.plot([phase, phase - 0.65 * 1.95], [0, 1.95], color="0.70", lw=1)
        line.set_clip_path(plane)
    ax.annotate("", xy=(2.35, 1.37), xytext=(1.55, 0.85),
                arrowprops=dict(arrowstyle="->", color=blue, lw=1.5))
    ax.text(1.20, 1.50, r"$\mathbf{k}_t=k_y\hat{\mathbf{y}}+k_z\hat{\mathbf{z}}$",
            color=blue, fontsize=11, bbox=dict(facecolor="0.975", edgecolor="none", pad=1.4))
    for endpoint in ((3.00, 0), (0, 2.20)):
        ax.annotate("", xy=endpoint, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", lw=0.95, color="0.2"))
    ax.text(3.04, -0.04, r"$\hat{\mathbf{y}}$", fontsize=11)
    ax.text(-0.15, 2.16, r"$\hat{\mathbf{z}}$", fontsize=11)
    ax.text(1.4, -0.31, "Lines of constant phase", ha="center", fontsize=10)


def draw_shifts(ax):
    ax.set(xlim=(-0.74, 2.43), ylim=(-0.64, 1.85))
    ax.axis("off")
    ax.set_title(r"Normal and temporal shifts of $E_j^n=E_jz^n$", fontsize=12)
    ax.axvspan(0, 2.39, ymin=0.09, ymax=0.91, color="0.97", zorder=-2)
    for j in range(3):
        ax.plot([j, j], [0.03, 1.09], color="0.77", ls="--", lw=0.7, zorder=-1)
        ax.text(j, -0.49, rf"$j={j}$", ha="center", va="center", fontsize=11)
        for height, time, offset in ((0, "n", -0.21), (1.12, "n+1", 0.20)):
            ax.plot(j, height, "o", ms=4.2, color=blue)
            ax.text(j, height + offset, rf"$E_{j}^{{{time}}}$",
                    ha="center", va="center", fontsize=12)
    for height, label in ((0, r"Step $n$"), (1.12, r"Step $n+1$")):
        ax.text(-0.13, height, label, fontsize=10, ha="right", va="center")
    for j in (0, 1):
        ax.annotate("", xy=(j + 0.94, 0), xytext=(j + 0.06, 0),
                    arrowprops=dict(arrowstyle="->", lw=1, color=blue))
        ax.text(j + 0.50, 0.08, r"$\times\,R$", color=blue, ha="center", va="bottom")
    for j, start, end, label, factor in (
        (0, 0.06, 1.06, "Forward", r"$\times\,z$"),
        (1, 1.06, 0.06, "Backward", r"$\times\,z^{-1}$"),
    ):
        ax.annotate("", xy=(j, end), xytext=(j, start),
                    arrowprops=dict(arrowstyle="->", lw=1, color="0.25"))
        ax.text(j + 0.10, 0.77, label, fontsize=9.5, va="center")
        ax.text(j + 0.10, 0.52, factor, fontsize=11, va="center")
    ax.text(0, 1.65, "Boundary", fontsize=10, ha="center")
    ax.text(1.50, 1.65, r"Outward ($+\hat{\mathbf{x}}$)", fontsize=10, ha="center")


def main():
    fig, (plane, shifts) = plt.subplots(1, 2, figsize=(8, 2.85), gridspec_kw={"width_ratios": (1, 1.55)})
    fig.subplots_adjust(left=0.025, right=0.985, top=0.86, bottom=0.04, wspace=0.07)
    draw_plane(plane)
    draw_shifts(shifts)
    fig.savefig(directory / "yee-exterior-mode.pdf", facecolor="white")
    fig.savefig(directory / "yee-exterior-mode.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
