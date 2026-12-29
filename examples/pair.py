"""Self-consistent 0.30c magnetic entry and drift from the same straight history."""

import argparse
import csv
from pathlib import Path

import numpy as np

from yee_boundary._spectrum import DT, SPEED, vacuum_history
from yee_boundary.history import straight_box
from yee_boundary.particles import Particle, deposit_charge, deposit_current

from .reference import Vacuum, fields, norm, regions

Q = 0.02
GAMMA = 1 / np.sqrt(1 - SPEED**2)
PLATEAU_BZ = -GAMMA * 0.17 / Q
ARMS = ("entry", "drift", "increment")


def guide(x, shift):
    def edge(start):
        s = np.clip((x - shift - start) / 1.5, 0.0, 1.0)
        return s**3 * (10 - 15 * s + 6 * s**2)

    return np.array([0.0, 0.0, PLATEAU_BZ * (edge(9.05) - edge(14.0))])


def _particle(start):
    return Particle(start, [GAMMA * SPEED, 0, 0], Q)


def _reference_arm(shape, start, steps, shift, straight, magnet):
    """Straight fields plus a zero-start vacuum response to J_actual - J_straight."""
    correction = Vacuum(shape, steps)
    particle = _particle(start)
    samples = np.empty_like(straight)
    positions = np.empty((steps + 1, 3))
    for n in range(steps + 1):
        u = samples[n]
        u[:] = straight[n] + fields(correction)
        positions[n] = particle.x
        if n == steps:
            break
        external = guide(particle.x[0], shift) if magnet else np.zeros(3)
        delta_j = particle.advance(u[:3], u[3:], DT, external)
        x0 = start + [n * DT * SPEED, 0, 0]
        x1 = start + [(n + 1) * DT * SPEED, 0, 0]
        deposit_current(delta_j, x0, x1, DT, -Q)
        correction.step(delta_j)
    return samples, positions


def _references(shape, start, steps, shift, order):
    straight = vacuum_history(shape, start, Q, range(steps + 1), halo=0, order=order)
    refs = []
    for magnet in (True, False):
        print(f"  vacuum reference for {'entry' if magnet else 'drift'}", flush=True)
        refs.append(_reference_arm(shape, start, steps, shift, straight, magnet))
    return refs


def _score(rows, candidates, refs, n, masks):
    a, b = candidates
    v, w = (ref[0][n] for ref in refs)
    for name, mask in masks.items():
        rows[name].append(
            [(norm(u - r, mask), norm(r, mask)) for u, r in ((a, v), (b, w), (a - b, v - w))]
        )


def run(*, long=False, reference=False, output=None, backend="numpy"):
    shape, steps, shift, order = (
        ((76, 16, 16), 240, 26, 144) if long else ((20, 16, 16), 80, 0, 192)
    )
    start = np.array([5.25 + shift, 6.35, 7.15])
    print(f"Loading {shape}, L=12, order=192, steps={steps}", flush=True)
    # The two trajectories are exactly identical until the first guide sample.
    entry = straight_box(shape, start, Q, vacuum_order=order, backend=backend)
    drift = entry.copy()
    boxes = (entry, drift)
    particles = (_particle(start), _particle(start))
    refs = _references(shape, start, steps, shift, order) if reference else None
    masks = regions(shape)
    rows = {name: [] for name in masks}
    trajectory = np.empty((steps + 1, 2, 3))
    gauss = np.zeros((steps + 1, 2, 3))
    first = None
    for n in range(steps + 1):
        for arm, (box, particle) in enumerate(zip(boxes, particles, strict=True)):
            trajectory[n, arm] = particle.x
            rho = np.zeros(shape)
            deposit_charge(rho, particle.x, Q)
            de, db = box.divergences()
            gauss[n, arm] = [abs(de - rho).max(), abs(db).max(), abs(de.sum() - Q)]
        if refs is not None:
            _score(rows, [fields(b) for b in boxes], refs, n, masks)
        if n == steps:
            break
        external = guide(particles[0].x[0], shift)
        if first is None:
            if not (
                np.array_equal(entry.E, drift.E)
                and np.array_equal(entry.B, drift.B)
                and np.array_equal(particles[0].x, particles[1].x)
                and np.array_equal(particles[0].u, particles[1].u)
            ):
                raise RuntimeError(f"arms diverged before guide sampling at step {n}")
            if external[2] != 0:
                first = n
        for box, particle, field in zip(boxes, particles, (external, np.zeros(3)), strict=True):
            box.step(particle.advance(box.E, box.B, DT, field))

    if first != 26:
        raise RuntimeError(f"first guide sample at {first}, expected 26")
    gauss /= abs(Q)
    print(f"First nonzero guide sample at step {first}")
    for i, arm in enumerate(ARMS[:2]):
        print(
            f"  {arm:5}  final x,y,z={trajectory[-1, i]}  "
            f"max Gauss, div B, flux / |Q|={gauss[:, i].max(axis=0)}"
        )
        if refs is not None:
            dx = np.linalg.norm(trajectory[:, i] - refs[i][1], axis=1)
            print(f"         max position error={dx.max():.6e} cells")
    curves = {}
    if refs is not None:
        print("Peak errors in order of entry, drift, entry minus drift")
        for name, rows_here in rows.items():
            data = np.asarray(rows_here)
            curves[name] = data[:, :, 0] / data[:, :, 1].max(axis=0)
            print(f"  {name:4}  {curves[name].max(axis=0)}  steps={curves[name].argmax(axis=0)}")
    if output is not None:
        _write_csv(Path(output), trajectory, gauss, curves)
    return curves


def _write_csv(path, trajectory, gauss, curves):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "step",
                *(f"{arm}_{d}" for arm in ARMS[:2] for d in "xyz"),
                *(f"{arm}_{k}_rel" for arm in ARMS[:2] for k in ("gauss", "div_b", "flux")),
                *(f"{region}_{arm}_rel" for region in curves for arm in ARMS),
            ]
        )
        for n in range(len(trajectory)):
            writer.writerow(
                [
                    n,
                    *trajectory[n].ravel(),
                    *gauss[n].ravel(),
                    *(v for curve in curves.values() for v in curve[n]),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    parser.add_argument(
        "--long", action="store_true", help="76x16x16, 240 steps instead of 20x16x16, 80 steps"
    )
    parser.add_argument(
        "--reference", action="store_true", help="compare to independent vacuum trajectories"
    )
    parser.add_argument("--output", type=Path, help="write per-step diagnostics to a CSV file")
    run(**vars(parser.parse_args()))
