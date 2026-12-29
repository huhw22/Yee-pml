"""Interior PIC coupling on the unit Yee grid, with one binomial pass per axis."""

import numpy as np


def _weights(frac):
    """CIC convolved with (1, 2, 1)/4 at offsets -1, 0, 1, 2."""
    return np.array([1 - frac, 2 - frac, 1 + frac, frac]) / 4


def _stencil(shape, pos):
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("position must be a finite xyz vector")
    base = np.floor(pos).astype(int)
    if np.any(base < 1) or np.any(base + 2 >= shape):
        raise ValueError("smoothed particle stencil leaves the physical grid")
    a, b, c = _weights(pos - base).T
    return tuple(slice(i - 1, i + 3) for i in base), np.einsum("i,j,k->ijk", a, b, c)


def deposit_charge(rho, position, charge):
    """Add smoothed nodal charge to rho in place."""
    patch, w = _stencil(rho.shape, np.asarray(position, dtype=float))
    rho[patch] += charge * w


def _chord(current, start, end, dt, charge):
    """Unsmoothed edge flux. Integrate the transverse CIC product in each cell."""
    step = end - start
    cuts = [0.0, 1.0]
    for d in range(3):
        if step[d] != 0:
            lo, hi = sorted((start[d], end[d]))
            for plane in range(int(np.floor(lo)) + 1, int(np.ceil(hi))):
                cuts.append((plane - start[d]) / step[d])
    cuts = np.unique(cuts)
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        left, right = start + a * step, start + b * step
        base = np.floor((left + right) / 2).astype(int)
        w = np.stack((1 - (left - base), left - base))
        dw = np.stack((left - right, right - left))
        for d in range(3):
            u, v = (d + 1) % 3, (d + 2) % 3
            scale = charge * (right[d] - left[d]) / dt
            for k, t in np.ndindex(2, 2):
                node = base.copy()
                node[u] += k
                node[v] += t
                wu, wv = w[k, u], w[t, v]
                du, dv = dw[k, u], dw[t, v]
                weight = wu * wv + (du * wv + wu * dv) / 2 + du * dv / 3
                current[(d, *node)] += scale * weight


def deposit_current(current, x0, x1, dt, charge):
    """Add the charge-conserving, smoothed segment current J^(n+1/2)."""
    x0, x1 = np.asarray(x0), np.asarray(x1)
    if x0.shape != (3,) or x1.shape != (3,) or not np.isfinite([*x0, *x1, charge]).all():
        raise ValueError("expected finite xyz endpoints and charge")
    lo = np.floor(np.minimum(x0, x1)).astype(int) - 1
    hi = np.floor(np.maximum(x0, x1)).astype(int) + 3
    if np.any(lo < 0) or np.any(hi > current.shape[1:]):
        raise ValueError("current stencil leaves the physical grid")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    patch = np.zeros((3, *(hi - lo + 2)))
    _chord(patch, x0 - lo + 1, x1 - lo + 1, dt, charge)
    for axis in range(1, 4):
        v = np.moveaxis(patch, axis, 0)
        patch = np.moveaxis((v[:-2] + 2 * v[1:-1] + v[2:]) / 4, 0, axis)
    current[(slice(None), *(slice(a, b) for a, b in zip(lo, hi, strict=True)))] += patch


def gather(electric, magnetic, x, dt):
    """Use the same smoothed weights on each staggered field. Center B in time."""
    x = np.asarray(x, dtype=float)
    e, b = np.zeros(3), np.zeros(3)
    basis = np.eye(3)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        offset = basis[i] * 0.5
        patch, w = _stencil(electric.shape[1:], x - offset)
        e[i] = np.sum(electric[i][patch] * w)
        patch, w = _stencil(magnetic.shape[1:], x - (0.5 - offset))

        def forward(component, axis, patch=patch):
            neighbor = list(patch)
            s = patch[axis]
            if s.stop >= electric.shape[axis + 1]:
                raise ValueError("time-centered gather leaves the physical grid")
            neighbor[axis] = slice(s.start + 1, s.stop + 1)
            return electric[component][tuple(neighbor)] - electric[component][patch]

        curl = forward(k, j) - forward(j, k)
        b[i] = np.sum(w * (magnetic[i][patch] - 0.5 * dt * curl))
    return e, b


class Particle:
    """Relativistic Boris pusher for position x^n and proper velocity u^(n-1/2)."""

    def __init__(self, position, u_half, charge, mass=1.0):
        self.x = np.array(position, dtype=float)
        self.u = np.array(u_half, dtype=float)
        self.charge, self.mass = float(charge), float(mass)
        if (
            self.x.shape != (3,)
            or self.u.shape != (3,)
            or self.mass <= 0
            or not np.isfinite([*self.x, *self.u, self.mass, self.charge]).all()
        ):
            raise ValueError("expected position and u_half vectors and a positive mass")

    def advance(self, electric, magnetic, dt, guide_b):
        """Move the particle. The external guide enters only the Lorentz force."""
        guide_b = np.asarray(guide_b, dtype=float)
        if guide_b.shape != (3,) or not np.isfinite(guide_b).all():
            raise ValueError("guide_b must be a finite xyz vector")
        e, b = gather(electric, magnetic, self.x, dt)
        half = self.charge * dt / (2 * self.mass)
        kick = half * e
        minus = self.u + kick
        t = half * (b + guide_b) / np.sqrt(1 + minus @ minus)
        prime = minus + np.cross(minus, t)
        u = minus + np.cross(prime, 2 * t / (1 + t @ t)) + kick
        x = self.x + dt * u / np.sqrt(1 + u @ u)
        current = np.zeros_like(electric)
        deposit_current(current, self.x, x, dt, self.charge)
        self.x, self.u = x, u
        return current
