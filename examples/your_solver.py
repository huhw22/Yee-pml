"""Keep your own arrays and Yee loop. The layer acts on individual differences.

Run with python -m examples.your_solver. To run this script outside the repo,
place a copy of yee_boundary/layer.py beside it named yee_boundary.py.
"""

import numpy as np

from yee_boundary import MatchedLayer


def advance(e, b, current, layer):
    """Advance caller-owned full fields. current covers only the physical box."""
    center = (slice(None, -1),) * 3
    dt = layer.dt

    # Faraday: positive-axis forward differences of E, then the negative curl.
    def de(k, d):
        high = list(center)
        high[d] = slice(1, None)
        diff = e[k][tuple(high)] - e[k][center]
        layer.correct_e_difference(diff, component=k, axis=d)
        return diff

    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        b[i][center] -= dt * (de(k, j) - de(j, k))

    # Ampere: backward differences of the NEW B. Low outer values are reset below.
    def db(k, d):
        diff = np.diff(b[k][center], axis=d, prepend=0.0)
        layer.correct_b_difference(diff, component=k, axis=d)
        return diff

    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        e[i][center] += dt * (db(k, j) - db(j, k))
    if current is not None:
        e[layer.physical] -= dt * current
    layer.restore_pec(e)


def current_loop(shape):
    """Four oriented edges of a square. Backward div J vanishes at every node."""
    x, y, z = (n // 2 for n in shape)
    current = np.zeros((3, *shape))
    current[0, x, y, z] = 1
    current[1, x + 1, y, z] = 1
    current[0, x, y + 1, z] = -1
    current[1, x, y, z] = -1
    return current


if __name__ == "__main__":
    layer = MatchedLayer((20, 16, 16), layers=6, dt=0.5)
    e = np.zeros(layer.field_shape)
    b = np.zeros_like(e)
    loop = current_loop(layer.shape)
    for n in range(120):
        current = np.sin(np.pi * (n + 0.5) / 12) ** 4 * loop if n < 12 else None
        advance(e, b, current, layer)
        if n + 1 in (12, 36, 72, 120):
            print(f"step {n + 1:3}   physical ||E|| = {np.linalg.norm(e[layer.physical]):.8e}")
