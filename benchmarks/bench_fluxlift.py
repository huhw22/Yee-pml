from time import perf_counter
import numpy as np
from scipy import signal
from bench_frozen import FrozenPml
from boundary import _initialize, E_OFFSETS, B_OFFSETS
from lattice_static import lattice_green, box_faces


class FluxLift(FrozenPml):
    def __init__(
        self, shape, dt, h=1.0, layers=6, kind="wall", fit_b=False, known_layer_initial=True
    ):
        super().__init__(shape, dt, h, layers=layers)
        self.kind = kind
        self.fit_b = fit_b
        self.known_layer_initial = known_layer_initial

    def _potential(self, grid, table, p, q, origin, actual, magnetic):
        if magnetic or self.h != 1.0:
            raise ValueError("Gauss initialization here is for electric flux on the unit Yee grid")
        rho = np.zeros(self.shape)
        for dim, shift in enumerate(E_OFFSETS):
            axes = [np.arange(n) + off for n, off in zip(self.shape, shift)]
            normal_e = np.broadcast_to(actual("E", dim, *np.ix_(*axes)), self.shape)
            axes[dim] = np.array([-1.0 + shift[dim]])
            low_shape = list(self.shape)
            low_shape[dim] = 1
            low = np.broadcast_to(actual("E", dim, *np.ix_(*axes)), low_shape)
            rho += np.diff(normal_e, axis=dim, prepend=low)
        self.initial_inferred_charge = rho.sum()
        pad = self.layers + 2
        shape = np.array(self.shape) + 2 * pad
        extent = [abs(np.arange(1 - n, n)) for n in shape]
        kernel = table[np.ix_(*extent)]
        source = np.zeros(shape)
        inner = tuple(slice(pad, pad + n) for n in self.shape)
        source[inner] = rho
        return signal.fftconvolve(source, kernel, mode="same"), pad

    def initialize(self, actual):
        before = perf_counter()
        g = self._grid
        p, q, origin = box_faces(self.shape)
        table = lattice_green(max(self.shape) + 2 * (self.layers + 2) + 2)
        e, pad = self._potential(g, table, p, q, origin, actual, False)
        b, _ = self._potential(g, table, p, q, origin, actual, True) if self.fit_b else (None, pad)

        def ref(kind, c, x, y, z):
            if kind == "B" and b is None:
                return 0.0
            offsets = E_OFFSETS[c] if kind == "E" else B_OFFSETS[c]
            i = [np.rint(v - shift).astype(int) + pad for v, shift in zip((x, y, z), offsets)]
            j = i.copy()
            if kind == "E":
                j[c] = j[c] + 1
                return e[tuple(i)] - e[tuple(j)]
            j[c] = j[c] - 1
            return b[tuple(j)] - b[tuple(i)]

        super().initialize(ref)
        if self.known_layer_initial:
            _initialize(g.E, g.B, g.lo, self.h, actual)
        else:
            # Only the physical initial fields and the measured boundary flux
            # are available. The layer starts from the lattice Coulomb field.
            _initialize(self.E, self.B, (0, 0, 0), self.h, actual)
        self._pec()
        self.initialization_seconds = perf_counter() - before

    def _modify(self, forward, i, d, diff):
        key = forward, i, d
        for (sl, mem, b, a, inv), before in zip(self._memory[key].strips, self.original[key]):
            raw = diff[sl]
            mem *= b
            mem += a * (raw - before)
            raw += mem
