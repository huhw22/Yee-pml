"""Compact divergence-free current pulse. Add --reference for the 200-step audit."""

import argparse

import numpy as np

from yee_boundary import MatchedYee

from .reference import Vacuum, fields, norm, regions


def source(shape):
    x, y, z = np.ix_(*(np.arange(n) - (n - 1) / 2 for n in shape))
    envelope = np.maximum(1 - (x / 3.2) ** 2 - (y / 3.2) ** 2 - (z / 3.2) ** 2, 0) ** 4
    a = np.array([0.85 * envelope, -0.65 * envelope, envelope])
    current = np.empty_like(a)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        current[i] = (a[k] - np.roll(a[k], 1, axis=j)) - (a[j] - np.roll(a[j], 1, axis=k))
    return current


def amplitude(n):
    if not 0 <= n < 36:
        return 0.0
    t = (n + 0.5) / 36
    return np.sin(np.pi * t) ** 4 * np.sin(6 * np.pi * t)


def run(reference=False, layers=12, steps=200, backend="numpy"):
    shape = (20, 16, 16)
    box = MatchedYee(shape, layers=layers, backend=backend)
    ref = Vacuum(shape, steps) if reference else None
    masks = regions(shape)
    pattern = source(shape)
    values, rows = [], []
    for n in range(steps + 1):
        u = fields(box)
        values.append(norm(u, masks["wall"]))
        if ref is not None:
            v = fields(ref)
            rows.append([(norm(u - v, mask), norm(v, mask)) for mask in masks.values()])
        if n < steps:
            current = amplitude(n) * pattern if n < 36 else None
            box.step(current)
            if ref is not None:
                ref.step(current)
    print(f"pulse  L={layers}  steps={steps}  final/peak wall field={values[-1] / max(values):.8e}")
    if ref is not None:
        data = np.asarray(rows)
        rel = data[:, :, 0] / data[:, :, 1].max(axis=0)
        for name, column in zip(masks, rel.T, strict=True):
            print(f"  {name:4}  peak error={column.max():.10e}  step={column.argmax()}")
        return rel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    parser.add_argument("--reference", action="store_true", help="also evolve a larger vacuum box")
    parser.add_argument("--layers", type=int, default=12)
    args = parser.parse_args()
    run(args.reference, args.layers, backend=args.backend)
