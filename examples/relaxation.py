"""Prescribe a 96-step displacement. Start at the discrete static equilibrium."""

import argparse
from pathlib import Path

import numpy as np

from yee_boundary.initial import static_box
from yee_boundary.particles import deposit_charge, deposit_current

from .reference import fields, norm, regions


def position(n):
    t = min(n / 96, 1.0)
    blend = t**3 * (10 - 15 * t + 6 * t**2)
    return np.array([5.25, 6.35, 7.15]) + blend * np.array([2.7, 0.8, -0.5])


def run(output=None, backend="numpy"):
    shape = (20, 16, 16)
    wall = regions(shape)["wall"]
    charge = 0.02
    rho = np.zeros(shape)
    deposit_charge(rho, position(0), charge)
    box = static_box(rho, backend=backend)

    # The final equilibrium is used only to measure the error.
    target = np.zeros(shape)
    deposit_charge(target, position(96), charge)
    equilibrium = fields(static_box(target, backend=backend))
    scale = norm(fields(box) - equilibrium, wall)
    errors = []
    for n in range(8193):
        errors.append(norm(fields(box) - equilibrium, wall) / scale)
        if n == 8192:
            break
        current = None
        if n < 96:
            current = np.zeros_like(box.E)
            deposit_current(current, position(n), position(n + 1), box.dt, charge)
        box.step(current)
    print(f"relaxation  steps=8192  final normalized wall error={errors[-1]:.10e}")
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            path,
            np.column_stack((np.arange(len(errors)), errors)),
            delimiter=",",
            header="step,wall_error",
            comments="",
            fmt=["%d", "%.16e"],
        )
    return np.asarray(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    parser.add_argument("--output", type=Path, help="write the error curve to CSV")
    run(**vars(parser.parse_args()))
