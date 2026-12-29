import numpy as np
from boundary import _Block, _check_grid, _initialize, _triple


class _LayerDerivative:
    """Two active absorption strips for one normal derivative at a Yee location."""

    def __init__(
        self, shape, dim, layers, shift, h, dt, sigma_max, kappa_max, alpha_max, order, dtype
    ):
        self.strips = []
        physical_width = shape[dim] - 2 * layers
        for start in (0, shape[dim] - layers):
            coord = np.arange(start, start + layers) - layers + shift
            depth = np.maximum(np.maximum(-coord, coord - physical_width), 0) / layers
            grade = depth**order
            sigma = sigma_max * grade
            kappa = 1 + (kappa_max - 1) * grade
            alpha = alpha_max * (1 - depth)
            exponent = -(sigma / kappa + alpha) * dt
            b = np.exp(exponent)
            denominator = kappa * (sigma + kappa * alpha)
            a = np.divide(
                sigma * np.expm1(exponent),
                denominator,
                out=np.zeros_like(sigma),
                where=denominator > 0,
            )
            section = [slice(None)] * 3
            section[dim] = slice(start, start + layers)
            slab = list(shape)
            slab[dim] = layers
            profile = [1] * 3
            profile[dim] = layers
            self.strips.append(
                (
                    tuple(section),
                    np.zeros(slab, dtype=dtype),
                    b.astype(dtype).reshape(profile),
                    a.astype(dtype).reshape(profile),
                    (1 / kappa).astype(dtype).reshape(profile),
                )
            )

    def apply(self, diff):
        for section, mem, b, a, inv_kappa in self.strips:
            d = diff[section]
            mem *= b
            mem += a * d
            d *= inv_kappa
            d += mem

    def reset(self):
        for _, mem, _, _, _ in self.strips:
            mem.fill(0)


class PmlBox:
    """Open boundary comparator with independently graded x/y/z PML operators.

    Default profile sigma_max=-(m+1) log(R)/(2*layers*h), kappa_max=1,
    alpha_max=0.05/h, sigma and kappa graded as depth**m and alpha linear
    from alpha_max at the interface to zero at the termination. R is a design
    plane-wave amplitude in the continuum; it is not a measured Yee reflection.
    The unsplit recurrence uses b=exp[-(sigma/kappa+alpha)*dt] and
    a=sigma*(b-1)/(kappa*(sigma+kappa*alpha)).
    """

    def __init__(
        self,
        shape,
        dt,
        h=1.0,
        layers=6,
        *,
        reflection=1e-6,
        order=3,
        kappa_max=1.0,
        alpha_max=None,
        dtype=np.float64,
    ):
        self.shape = _triple(shape)
        self.layers, self.dt, self.h = int(layers), float(dt), float(h)
        _check_grid(self.shape, self.dt, self.h)
        if self.layers < 1 or not 0 < reflection < 1 or kappa_max < 1 or order < 1:
            raise ValueError("need positive layers and grade, 0<R<1, and kappa_max>=1")
        self.sigma_max = -(order + 1) * np.log(reflection) / (2 * self.layers * self.h)
        self.alpha_max = 0.05 / self.h if alpha_max is None else float(alpha_max)
        if self.alpha_max < 0:
            raise ValueError("alpha_max must be nonnegative")
        self.kappa_max, self.order, self.reflection = kappa_max, order, reflection
        lo = (-self.layers,) * 3
        hi = tuple(n + self.layers for n in self.shape)
        self._grid = _Block(lo, hi, dtype)
        self._physical = (slice(None),) + tuple(
            slice(self.layers, self.layers + n) for n in self.shape
        )
        self.E = self._grid.E[self._physical]
        self.B = self._grid.B[self._physical]
        self._memory = {}
        for forward, shift in ((True, 0.5), (False, 0.0)):
            for i in range(3):
                for d in range(3):
                    if d != i:
                        self._memory[forward, i, d] = _LayerDerivative(
                            self._grid.shape,
                            d,
                            self.layers,
                            shift,
                            self.h,
                            self.dt,
                            self.sigma_max,
                            kappa_max,
                            self.alpha_max,
                            order,
                            dtype,
                        )

    def _pec(self):
        # E tangential is located at integer face positions. The low outer
        # plane is stored, while its high counterpart lies in the zero halo.
        for d in range(3):
            face = [slice(None)] * 3
            face[d] = 0
            for c in range(3):
                if c != d:
                    self._grid.E[c][tuple(face)] = 0

    def initialize(self, sampler):
        g = self._grid
        _initialize(g.E, g.B, g.lo, self.h, sampler)
        for memory in self._memory.values():
            memory.reset()
        self._pec()

    def _curl(self, forward):
        g = self._grid
        if forward:
            src, dst = g.e, g.B
            high, low, factor = g.upper, [g.center] * 3, -self.dt / self.h
        else:
            src, dst = g.b, g.E
            high, low, factor = [g.center] * 3, g.lower, self.dt / self.h
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            np.subtract(src[k][high[j]], src[k][low[j]], out=g.scratch_j)
            np.subtract(src[j][high[k]], src[j][low[k]], out=g.scratch_k)
            self._memory[forward, i, j].apply(g.scratch_j)
            self._memory[forward, i, k].apply(g.scratch_k)
            g.scratch_j -= g.scratch_k
            g.scratch_j *= factor
            dst[i] += g.scratch_j

    def step_b(self):
        self._curl(True)

    def step_e(self, current=None):
        self._curl(False)
        if current is not None:
            if np.shape(current) != self.E.shape:
                raise ValueError("deposited current must be supplied on the physical grid")
            self.E -= self.dt * current
        self._pec()

    def step(self, current=None):
        self.step_b()
        self.step_e(current)
