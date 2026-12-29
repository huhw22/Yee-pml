"""Compare two implementations of the same six-face layer, excluding setup."""

import argparse
from time import perf_counter_ns

import numpy as np

from yee_boundary import MatchedYee


def compare(layers):
    shape = (20, 16, 16)
    boxes = [MatchedYee(shape, layers=layers, backend=b) for b in ("numpy", "numba")]
    current = np.random.default_rng(20261204 + layers).uniform(-1e-4, 1e-4, (3, *shape))
    for box in boxes:
        for _ in range(12):
            box.step(current)

    times = np.empty((2, 12, 40), dtype=np.int64)
    for block in range(12):
        for i in (0, 1) if block % 2 == 0 else (1, 0):
            step = boxes[i].step
            for n in range(40):
                start = perf_counter_ns()
                step(current)
                times[i, block, n] = perf_counter_ns() - start

    a, b = boxes
    pairs = [(a.E_full, b.E_full), (a.B_full, b.B_full)]
    pairs.extend((state, b.layer._strips[key]) for key, state in a.layer._strips.items())
    for u, v in pairs:
        np.testing.assert_allclose(u, v, rtol=0, atol=2e-13, equal_nan=False)
    gap = max(np.max(np.abs(u - v)) for u, v in pairs)
    plain, compiled = np.median(times, axis=(1, 2)) / 1e6
    print(f"L={layers}  NumPy={plain:.3f} ms  Numba={compiled:.3f} ms  max gap={gap:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=12)
    compare(parser.parse_args().layers)
