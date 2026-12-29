"""Change only layer thickness. Compare all runs against the same vacuum pulse."""

import argparse
from pathlib import Path

import numpy as np

from yee_boundary import MatchedYee

from .pulse import amplitude, source
from .reference import Vacuum, fields, norm, regions


def compare(widths=(4, 8, 12), steps=200):
    shape = (20, 16, 16)
    wall = regions(shape)["wall"]
    ref = Vacuum(shape, steps)
    boxes = [MatchedYee(shape, layers=width) for width in widths]
    pattern = source(shape)
    peak = 0.0
    errors = []
    for n in range(steps + 1):
        vacuum = fields(ref)
        peak = max(peak, norm(vacuum, wall))
        errors.append([norm(fields(box) - vacuum, wall) for box in boxes])
        if n < steps:
            current = amplitude(n) * pattern if n < 36 else None
            ref.step(current)
            for box in boxes:
                box.step(current)
    return np.asarray(errors) / peak


def plot(widths, errors, path):
    """Optional dependency. Only the figure needs matplotlib."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.6, 4.3), layout="constrained")
    ax.set_title(
        "Near-wall field error at three layer thicknesses", loc="left", pad=16, weight="bold"
    )
    ax.axvspan(0, 36, color="#edf1f5")
    ax.text(18, 0.91, "Source on", transform=ax.get_xaxis_transform(), ha="center", color="#495869")
    for width, curve, color in zip(
        widths, errors.T, ("#c05624", "#2563ab", "#07785f"), strict=True
    ):
        peak = curve.argmax()
        ax.semilogy(curve, color=color, linewidth=2, label=f"L = {width}")
        ax.plot(peak, curve[peak], "o", color=color, markersize=5)
        ax.annotate(
            f"{curve[peak]:.2e}",
            (peak, curve[peak]),
            xytext=(0, 9),
            textcoords="offset points",
            color=color,
            ha="center",
            weight="bold",
        )
    ax.set(
        xlim=(0, len(errors) - 1),
        ylim=(1e-9, 1),
        xlabel="Yee step",
        ylabel="Normalized near-wall field error",
    )
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", color="#dce3eb")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors="#34465b")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="also save the curves with matplotlib")
    args = parser.parse_args()
    widths = (4, 8, 12)
    curves = compare(widths)
    for width, curve in zip(widths, curves.T, strict=True):
        print(f"L={width:2}  peak wall error={curve.max():.8e}  step={curve.argmax()}")
    if args.plot:
        plot(widths, curves, args.plot)
