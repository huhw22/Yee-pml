"""Independent vacuum Yee reference for compact sources with zero initial fields."""

import numpy as np


class Vacuum:
    """Retain only sites that can affect the physical box within a fixed window.

    In one Yee step the stencil moves at most one index per axis. After t steps
    the disturbed region is within t cells. Only the next (steps-t) cells can
    feed the remaining observations. The B half-step needs one extra low plane.
    """

    def __init__(self, shape, steps, dt=0.5):
        self.shape, self.steps, self.dt = shape, steps, dt
        self.pad = steps // 2 + 2
        self._e = np.zeros((3, *(n + 2 * self.pad for n in shape)))
        self._b = np.zeros_like(self._e)
        self.n = 0
        physical = self._region(0)
        self.E = self._e[(slice(None), *physical)]
        self.B = self._b[(slice(None), *physical)]

    def _region(self, radius, extra_low=0):
        return tuple(
            slice(self.pad - radius - extra_low, self.pad + n + radius) for n in self.shape
        )

    def step(self, current):
        if self.n >= self.steps:
            raise ValueError("vacuum reference window exhausted")
        self.n += 1
        r = min(self.n, self.steps - self.n)
        for src, dst, shift in ((self._e, self._b, 1), (self._b, self._e, -1)):
            center = self._region(r, extra_low=int(shift > 0))
            for d in range(3):
                neighbor = list(center)
                s = center[d]
                neighbor[d] = slice(s.start + shift, s.stop + shift)
                j, k = (d + 1) % 3, (d + 2) % 3
                dst[j][center] += self.dt * (src[k][tuple(neighbor)] - src[k][center])
                dst[k][center] -= self.dt * (src[j][tuple(neighbor)] - src[j][center])
        if current is not None:
            self.E[:] -= self.dt * current


def regions(shape):
    wall = np.ones(shape, dtype=bool)
    wall[2:-2, 2:-2, 2:-2] = False
    core = np.zeros(shape, dtype=bool)
    core[3:-3, 3:-3, 3:-3] = True
    return {"wall": wall, "core": core, "full": np.ones(shape, dtype=bool)}


def fields(box):
    return np.concatenate((box.E, box.B))


def norm(field, mask):
    return np.linalg.norm(field[:, mask])
