"""Six-face matched layer for the isotropic vacuum Yee grid. NumPy, with optional Numba kernels.

Choose the smallest interface that fits your code.
  NormalChain    One polarization on one face, with caller-owned histories.
  MatchedLayer   Correct directional differences in an existing 3D solver.
  MatchedYee     A complete leapfrog loop using those same corrections.

Units h = c = epsilon_0 = mu_0 = 1. The source stays in the physical box.
"""

from operator import index

import numpy as np


def profile(layers):
    """Static lengths and pole rates, including the first lossless link."""
    if layers < 2:
        raise ValueError("layers must be at least 2 including the vacuum link")
    k = np.array([0.01, np.sqrt(8.0)])
    v_min, v_max = k / np.sqrt(4.0 + k**2)
    edges = np.geomspace(v_max, v_min, layers)
    lengths = np.r_[1.0, 1.0 / np.sqrt(edges[:-1] * edges[1:])]
    sigma = np.full(layers, 2.0 * np.sqrt(3.0))
    sigma[0] = 0.0
    alpha = np.ones(layers)  # unused on the lossless link
    alpha[1:] = sigma[1:] / (lengths[1:] - 1.0)
    return lengths, sigma, alpha


def _pole(rate, drive, dt):
    denom = 2.0 + dt * rate
    return (2.0 - dt * rate) / denom, dt * drive / denom


class NormalChain:
    """Precompute one set of coefficients for all independent normal lines.

    Work arrays have shape (layers - 1, ...) in outward order, e.g. (11,)
    for one line or (11, ny, nz) for a batch. Use separate floating arrays
    for the input difference and each history. Both methods operate in place.
    """

    def __init__(self, layers=12, dt=0.5):
        if not 0.0 < dt < 1.0 / np.sqrt(3.0):
            raise ValueError("require 0 < dt < 1/sqrt(3) in normalized units")
        self.layers = index(layers)
        _, sigma, alpha = profile(self.layers)
        b_e, c_e = _pole(alpha + sigma, -sigma, dt)
        b_p, c_p = _pole(alpha, sigma, dt)
        c_m = c_e / 4.0

        # Diagonals of A^T(1+c_+)A + D^T(1/4+c_-)D. Factor once as LDL^T.
        diag = 1.0 + (c_p[:-1] + c_p[1:]) / 4.0 + c_m[:-1] + c_m[1:]
        off = c_p[1:-1] / 4.0 - c_m[1:-1]
        self.lower = np.empty_like(off)
        for j, value in enumerate(off):
            self.lower[j] = value / diag[j]
            diag[j + 1] -= self.lower[j] * value
        self.inv_diag = 1.0 / diag
        self.be, self.ce, self.bp, self.cp = (v[1:] for v in (b_e, c_e, b_p, c_p))

        self.direct = 1 + self.ce
        self.ge = (1 + self.be) * self.ce
        self.gp = (1 + self.bp) * self.cp / 2
        self.gm = self.ge / 4

    def _layout(self, raw, *histories):
        if raw.ndim < 1 or raw.shape[0] != self.layers - 1:
            raise ValueError("the first axis must have length layers - 1")
        for arr in (raw, *histories):
            if arr.shape != raw.shape or arr.dtype.kind != "f" or not arr.flags.writeable:
                raise ValueError("use writable floating arrays of equal shape")
        return (self.layers - 1,) + (1,) * (raw.ndim - 1)

    def faraday(self, raw, h_e):
        """Correct forward E differences on links 2..L, then advance the memory."""
        layout = self._layout(raw, h_e)
        corrected = self.direct.reshape(layout) * raw + h_e
        h_e[:] = self.be.reshape(layout) * h_e + self.ge.reshape(layout) * raw
        raw[:] = corrected

    def ampere(self, q, h_plus, h_minus):
        """Correct backward B differences on nodes 1..L-1, then update both histories."""
        layout = self._layout(q, h_plus, h_minus)
        # Link 1 carries no memory. q[0] is node 1, h_plus[0] is link 2.
        q[0] = q[0] - 0.5 * h_plus[0] + h_minus[0]
        q[1:] -= 0.5 * (h_plus[:-1] + h_plus[1:])
        q[1:] -= h_minus[:-1] - h_minus[1:]
        for j, factor in enumerate(self.lower):
            q[j + 1] -= factor * q[j]
        q *= self.inv_diag.reshape(layout)
        for j in reversed(range(len(self.lower))):
            q[j] -= self.lower[j] * q[j + 1]

        # Adjacent corrected nodes drive both memories. q_L = 0 at the PEC.
        right = np.empty_like(q)
        right[:-1] = q[1:]
        right[-1] = 0.0
        h_plus[:] = self.bp.reshape(layout) * h_plus + self.gp.reshape(layout) * (q + right)
        h_minus[:] = self.be.reshape(layout) * h_minus + self.gm.reshape(layout) * (right - q)


class MatchedLayer:
    """State for six faces. The caller owns the fields and time loop.

    Correct each raw directional difference once per half-step, before
    applying curl signs or dt. component is the field being differentiated.
    Low and high strips use the same positive Cartesian difference convention.
    """

    def __init__(self, shape, *, layers=12, dt=0.5, backend="numpy"):
        self.shape = tuple(index(n) for n in shape)
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("shape must consist of three positive integers")
        self.layers, self.dt = index(layers), float(dt)
        self.chain = NormalChain(self.layers, self.dt)
        self.diff_shape = tuple(n + 2 * self.layers for n in self.shape)
        # An extra positive plane holds the upper PEC. The lower PEC is at 0.
        self.field_shape = (3, *(n + 1 for n in self.diff_shape))
        self.physical = (slice(None), *(slice(layers, layers + n) for n in self.shape))
        self._strips = {}
        self.backend = backend
        if backend == "numba":
            try:
                from ._compiled import apply_strip
            except ImportError as exc:
                raise ImportError(
                    "Install the complete package with the fast extra for Numba"
                ) from exc
            self._compiled = apply_strip
        elif backend != "numpy":
            raise ValueError("backend must be 'numpy' or 'numba'")
        # One reusable contiguous workspace for strided Ampere strips.
        if backend == "numpy":
            a, b, c = sorted(self.diff_shape)
            self._work = np.empty((self.layers - 1) * b * c)
        for d in range(3):
            transverse = tuple(n for a, n in enumerate(self.diff_shape) if a != d)
            for k in range(3):
                if k == d:
                    continue
                for side in (0, 1):
                    # Per polarization and face, store only h_E, h_+, h_-.
                    self._strips[k, d, side] = np.zeros((3, self.layers - 1, *transverse))

    def _strip(self, diff, d, side, forward):
        lines = np.moveaxis(diff, d, 0)
        count = self.layers - 1
        if side:
            return lines[-count:]
        # Link j sits at -j on the low side. The outermost node is fixed.
        return lines[:count][::-1] if forward else lines[1 : count + 1][::-1]

    def reset(self):
        """Clear all three memories for a new zero-history calculation."""
        for state in self._strips.values():
            state.fill(0)

    def load_static(self, phi):
        """Set equilibrium memories and return the full initial electric field.

        phi is the lattice Coulomb potential on nodes -1..N along each axis.
        The one-cell collar includes the normal samples needed for Gauss's law.
        """
        phi = np.asarray(phi, dtype=float)
        expected = tuple(n + 2 for n in self.shape)
        if phi.shape != expected or not np.isfinite(phi).all():
            raise ValueError(f"expected a finite potential of shape {expected}")
        L = self.layers
        psi = np.zeros(self.field_shape[1:])
        psi[tuple(slice(L - 1, L + n + 1) for n in self.shape)] = phi
        ell = profile(L)[0]
        electric = np.zeros(self.field_shape)
        # E_star is a stretched gradient. Its stretched curl vanishes.
        for d, n in enumerate(self.shape):
            stretch = np.r_[ell[::-1], np.ones(n), ell]
            values = np.moveaxis(psi, d, 0)
            np.moveaxis(electric[d], d, 0)[:-1] = -np.diff(values, axis=0) / stretch[:, None, None]
        self.reset()
        gain = (self.chain.ge / (1 - self.chain.be))[:, None, None]
        for (k, d, side), state in self._strips.items():
            raw = np.diff(np.moveaxis(electric[k], d, 0)[:, :-1, :-1], axis=0)
            n = L - 1
            state[0] = gain * (raw[-n:] if side else raw[:n][::-1])
        return electric

    def _correct(self, diff, component, axis, forward):
        if diff.shape != self.diff_shape:
            raise ValueError(f"expected directional difference of shape {self.diff_shape}")
        k, d = index(component), index(axis)
        if k == d or k not in range(3) or d not in range(3):
            raise ValueError("component and axis must be distinct members of 0, 1, 2")
        if diff.dtype.kind != "f" or not diff.flags.writeable:
            raise ValueError("use writable floating-point differences")
        if self.backend == "numba":
            # The compiled kernels reshape a contiguous view. Copy back for
            # callers that supply a strided view into an external Yee grid.
            buf = np.ascontiguousarray(diff)
            for side in (0, 1):
                self._compiled(buf, d, side, forward, self._strips[k, d, side], self.chain)
            if buf is not diff:
                diff[:] = buf
            return
        for side in (0, 1):
            raw = self._strip(diff, d, side, forward)
            h_e, h_plus, h_minus = self._strips[k, d, side]
            if forward:
                self.chain.faraday(raw, h_e)
            else:
                q = self._work[: raw.size].reshape(raw.shape)
                q[:] = raw
                self.chain.ampere(q, h_plus, h_minus)
                raw[:] = q

    def correct_e_difference(self, diff, *, component, axis):
        """In place, correct E_k[m+1] - E_k[m] for the Faraday half-step."""
        self._correct(diff, component, axis, True)

    def correct_b_difference(self, diff, *, component, axis):
        """In place, correct B_k[m] - B_k[m-1] for the Ampere half-step."""
        self._correct(diff, component, axis, False)

    def restore_pec(self, electric):
        """Restore tangential E on all six outer planes after the E update."""
        if electric.shape != self.field_shape or electric.dtype.kind != "f":
            raise ValueError(f"expected floating electric field of shape {self.field_shape}")
        for k in range(3):
            for d in range(3):
                if d != k:
                    np.moveaxis(electric[k], d, 0)[[0, -1]] = 0.0


class MatchedYee:
    """Ready-to-run Yee loop. Physical E and B views are at n and n-1/2.

    For use in another solver, take layer, E_full and B_full together.
    E_full and B_full include the matched region and the extra high plane.
    """

    def __init__(self, shape, *, layers=12, dt=0.5, backend="numpy"):
        self.layer = MatchedLayer(shape, layers=layers, dt=dt, backend=backend)
        self.shape, self.layers, self.dt = self.layer.shape, self.layer.layers, self.layer.dt
        self.E_full = np.zeros(self.layer.field_shape)
        self.B_full = np.zeros_like(self.E_full)
        self.E = self.E_full[self.layer.physical]
        self.B = self.B_full[self.layer.physical]

    def _difference(self, field, k, d, forward):
        if forward:
            center = (slice(None, -1),) * 3
            high = list(center)
            high[d] = slice(1, None)
            diff = field[k][tuple(high)] - field[k][center]
            self.layer.correct_e_difference(diff, component=k, axis=d)
        else:
            # The low plane is restored by the PEC, so its outside neighbor is unused.
            diff = np.diff(field[k, :-1, :-1, :-1], axis=d, prepend=0.0)
            self.layer.correct_b_difference(diff, component=k, axis=d)
        return diff

    def step(self, current=None):
        """Advance one leapfrog step with J^(n+1/2) on the physical grid only."""
        if current is not None:
            current = np.array(current, dtype=float, copy=True)
            if current.shape != self.E.shape or not np.isfinite(current).all():
                raise ValueError("current must be finite with shape (3, nx, ny, nz)")
        e, b = self.E_full, self.B_full
        for forward, src, dst, scale in ((True, e, b, -self.dt), (False, b, e, self.dt)):
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                curl = self._difference(src, k, j, forward) - self._difference(src, j, k, forward)
                dst[i, :-1, :-1, :-1] += scale * curl
        if current is not None:
            self.E[:] -= self.dt * current
        self.layer.restore_pec(e)

    def divergences(self):
        """Return backward div E and forward div B including normal face samples."""
        div_e, div_b = np.zeros(self.shape), np.zeros(self.shape)
        inner = self.layer.physical[1:]
        for d, s in enumerate(inner):
            low, high = list(inner), list(inner)
            low[d] = slice(s.start - 1, s.stop - 1)
            high[d] = slice(s.start + 1, s.stop + 1)
            div_e += self.E[d] - self.E_full[(d, *low)]
            div_b += self.B_full[(d, *high)] - self.B[d]
        return div_e, div_b

    def copy(self):
        """Independent branch from the current fields and three memories."""
        box = MatchedYee(self.shape, layers=self.layers, dt=self.dt, backend=self.layer.backend)
        box.E_full[:] = self.E_full
        box.B_full[:] = self.B_full
        for key, state in self.layer._strips.items():
            box.layer._strips[key][:] = state
        return box
