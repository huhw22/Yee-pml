"""Hold a fixed interior charge without recomputing its Coulomb field."""

import argparse

import numpy as np

from yee_boundary.initial import static_box
from yee_boundary.particles import deposit_charge

from .reference import fields, norm, regions


def run(backend="numpy"):
    rho = np.zeros((20, 16, 16))
    deposit_charge(rho, [5.25, 6.35, 7.15], 0.02)
    box = static_box(rho, backend=backend)
    wall = regions(rho.shape)["wall"]
    initial = fields(box)
    peak = 0.0
    for _ in range(80):
        box.step()
        peak = max(peak, norm(fields(box) - initial, wall))
    relative = peak / norm(initial, wall)
    div_e, div_b = box.divergences()
    print(f"static  steps=80  peak relative wall drift={relative:.6e}")
    print(
        f"  final flux={div_e.sum():.12g}  max |div E - rho|={abs(div_e - rho).max():.3e}"
        f"  max |div B|={abs(div_b).max():.3e}"
    )
    return relative


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    run(**vars(parser.parse_args()))
