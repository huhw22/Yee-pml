import numpy as np

E_OFFSETS = ((0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5))
B_OFFSETS = ((0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0))


def _triple(value):
    if np.isscalar(value):
        return (int(value),) * 3
    values = tuple(map(int, value))
    if len(values) != 3:
        raise ValueError("expected three grid directions")
    return values


def _check_grid(shape, dt, h):
    if min(shape) < 1 or not (dt > 0 and h > 0 and dt / h <= 1 / np.sqrt(3)):
        raise ValueError("need positive cells and 0 < dt/h <= 1/sqrt(3)")


def _initialize(E, B, origin, h, sample):
    for name, array, offsets in (("E", E, E_OFFSETS), ("B", B, B_OFFSETS)):
        for c, shift in enumerate(offsets):
            axes = [
                h * (np.arange(n) + start + offset)
                for n, start, offset in zip(array.shape[1:], origin, shift)
            ]
            x, y, z = np.ix_(*axes)
            array[c] = sample(name, c, x, y, z)


class _Block:
    def __init__(self, lo, hi, dtype):
        self.lo, self.hi = lo, hi
        self.shape = tuple(b - a for a, b in zip(lo, hi))
        halo_shape = tuple(n + 2 for n in self.shape)
        self.e = np.zeros((3, *halo_shape), dtype=dtype)
        self.b = np.zeros_like(self.e)
        self.E = self.e[:, 1:-1, 1:-1, 1:-1]
        self.B = self.b[:, 1:-1, 1:-1, 1:-1]
        self.scratch_j = np.empty(self.shape, dtype=dtype)
        self.scratch_k = np.empty_like(self.scratch_j)
        self.center = (slice(1, -1),) * 3
        self.upper = []
        self.lower = []
        for d in range(3):
            upper, lower = list(self.center), list(self.center)
            upper[d], lower[d] = slice(2, None), slice(None, -2)
            self.upper.append(tuple(upper))
            self.lower.append(tuple(lower))

    def curl_step(self, forward, factor):
        if forward:
            src, dst = self.e, self.B
            high, low = self.upper, [self.center] * 3
        else:
            src, dst = self.b, self.E
            high, low = [self.center] * 3, self.lower
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            np.subtract(src[k][high[j]], src[k][low[j]], out=self.scratch_j)
            np.subtract(src[j][high[k]], src[j][low[k]], out=self.scratch_k)
            self.scratch_j -= self.scratch_k
            self.scratch_j *= factor
            dst[i] += self.scratch_j
