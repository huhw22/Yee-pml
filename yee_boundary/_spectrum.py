"""Quadrature for the fixed +x history, moving 3 cells every 20 steps.

The phase convention is z = exp(-i theta). Spatial and temporal aliasing of
the deposited chord are retained. The last spatial integral uses residues.
"""

from functools import cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from .particles import _weights

DT = 0.5
SHIFT = 3
PERIOD = 20
SPEED = SHIFT / (PERIOD * DT)


def _period(pos0, charge):
    """x-projected CIC before smoothing. Cumulative flux is exact in 1D."""
    cells = np.arange(int(np.floor(pos0[0])), int(np.floor(pos0[0])) + SHIFT + 2)
    positions = pos0[0] + np.arange(PERIOD + 1) * SHIFT / PERIOD
    rho = charge * np.maximum(1 - np.abs(cells - positions[:, None]), 0)
    j = -np.cumsum(np.diff(rho, axis=0), axis=1) / DT
    j[:, -1] = 0.0
    return rho[:-1], j, cells


@cache
def _gauss_rule(order: int):
    return leggauss(order)


def quad_sections(cuts, order: int) -> tuple[np.ndarray, np.ndarray]:
    g, w = _gauss_rule(order)
    angle = np.pi * (g + 1.0) / 2.0
    frac = (1.0 - np.cos(angle)) / 2.0
    weights = w * np.pi * np.sin(angle) / 4.0
    pts, measure = [], []
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        pts.extend(low + (high - low) * frac)
        measure.extend(weights * (high - low) / np.pi)
    return np.array(pts), np.array(measure)


def _kx_nodes(ell: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    def offset_fn(k):
        theta = (SHIFT * k + 2.0 * np.pi * ell) / PERIOD
        return 4.0 * np.sin(k / 2.0) ** 2 - 16.0 * np.sin(theta / 2.0) ** 2

    probe = np.linspace(0.0, np.pi, 257)
    cuts = [0.0, np.pi]
    for level in (0.0, -4.0, -8.0):
        dist = offset_fn(probe) - level
        for idx in np.flatnonzero(dist[:-1] * dist[1:] < 0.0):
            cuts.append(
                brentq(
                    lambda v, level=level: offset_fn(v) - level,
                    probe[idx],
                    probe[idx + 1],
                    xtol=2.0e-15,
                )
            )
    if SHIFT != 0:
        for n_mult in range(-2, abs(SHIFT) + 3):
            k_zero = (PERIOD * n_mult * np.pi - 2.0 * np.pi * ell) / SHIFT
            if 0.0 < k_zero < np.pi:
                cuts.append(k_zero)
    cuts = [0.0, *sorted(v for v in set(cuts) if 1.0e-12 < v < np.pi - 1.0e-12), np.pi]
    return quad_sections(cuts, order)


def _transverse_nodes(k, theta, order):
    """Split real k_y at the outgoing root's two branch points.

    Evaluate p and p+4 separately using trigonometric differences close to
    each cut. This avoids subtracting nearly equal numbers in the radicand.
    """
    offset = 4.0 * np.sin(k / 2.0) ** 2 - 16.0 * np.sin(theta / 2.0) ** 2
    cuts = [0.0, np.pi]
    turning = {}
    for level in (0.0, -4.0):
        v = (level - offset) / 4.0
        if 0.0 < v < 1.0:
            turning[level] = 2.0 * np.arcsin(np.sqrt(v))
            cuts.append(turning[level])
    ky, wy = quad_sections(sorted(cuts), order)
    distance = {}
    for level in (0.0, -4.0):
        if level in turning:
            orig = turning[level]
            distance[level] = 4.0 * np.sin((abs(ky) + orig) / 2.0) * np.sin((abs(ky) - orig) / 2.0)
        elif offset + 4.0 <= level:
            distance[level] = (offset + 4.0 - level) - 4.0 * np.cos(ky / 2.0) ** 2
        else:
            distance[level] = (offset - level) + 4.0 * np.sin(ky / 2.0) ** 2
    pval, p4 = distance[0.0], distance[-4.0]
    ev = (pval > 0.0) | (p4 < 0.0)
    denom = np.empty_like(pval, dtype=complex)
    denom[ev] = np.sign(pval[ev] + 2.0) * np.sqrt(pval[ev] * p4[ev])
    denom[~ev] = -1j * np.sign(np.sin(theta)) * np.sqrt(-pval[~ev] * p4[~ev])
    root = 2.0 / (2.0 + pval + denom)
    return ky, wy, pval, root, denom


def vacuum_history(shape, position, charge, times, *, halo=1, order=144):
    """Straight, infinite-lattice (E^n,B^(n-1/2)) in vacuum, with halo.

    Solve one period using real-axis quadrature, then translate by integer
    cells for each requested frame. No absorbing layer enters this solution.
    """
    pos0 = np.asarray(position, dtype=float)
    times_list = list(times)
    nx, ny, nz = [n + 2 * halo for n in shape]
    total = np.zeros((len(times_list), 6, nx, ny, nz), dtype=float)
    shifts = np.array([SHIFT * (t // PERIOD) for t in times_list])
    low, high = -int(max(shifts)), -int(min(shifts))
    ext_shape = (shape[0] + high - low, shape[1], shape[2])
    origin = (low, 0, 0)

    axes = [
        np.arange(lo - halo, lo + size + halo + 1)
        for lo, size in zip(origin, ext_shape, strict=True)
    ]
    x, y, z = axes
    rho, jx, coords = _period(pos0, charge)
    phase = np.arange(PERIOD)
    steps_mod = np.arange(PERIOD, dtype=int)
    pshape = (PERIOD, len(x), len(y), len(z))
    potential = np.zeros(pshape)
    vector = np.zeros(pshape)
    vector_dot = np.zeros(pshape)

    iy, iz = np.floor(pos0[1:]).astype(int)
    fy, fz = pos0[1:] - [iy, iz]
    wz4 = _weights(fz)

    for ell in range(PERIOD):
        kx, wx = _kx_nodes(ell, order)
        theta = (SHIFT * kx + 2.0 * np.pi * ell) / PERIOD
        phase_x = np.exp(-1j * np.outer(coords, kx))
        phase_t = np.exp(1j * np.outer(phase, theta))
        bx_factor = np.cos(kx / 2.0) ** 2
        coeff_phi = bx_factor * (phase_t * (rho @ phase_x)).mean(axis=0)
        coeff_a = bx_factor * (phase_t * (jx @ phase_x)).mean(axis=0)

        yz_rows = []
        for k_val, th_val in zip(kx, theta, strict=True):
            ky, wy, _, root, denom = _transverse_nodes(k_val, th_val, order)
            by_factor = np.cos(ky / 2.0) ** 2
            yweight = (
                (1.0 - fy) * np.cos((y[:, None] - iy) * ky)
                + fy * np.cos((y[:, None] - iy - 1) * ky)
            ) * (wy * by_factor)
            zweight = sum(wz4[s] * (root[:, None] ** np.abs(z - (iz + s - 1))) for s in range(4))
            yz_rows.append((yweight @ (zweight / denom[:, None])).ravel())
        yz = np.stack(yz_rows)
        base = (
            np.exp(-1j * steps_mod[:, None, None] * theta + 1j * x[None, :, None] * kx) * wx
        ).reshape(-1, len(kx))
        for target_arr, coeff in (
            (potential, coeff_phi),
            (vector, coeff_a * np.exp(1j * theta)),
            (vector_dot, coeff_a * (-np.expm1(1j * theta)) / DT),
        ):
            target_arr += ((base * coeff) @ yz).real.reshape(pshape)

    core = (slice(None), slice(None, -1), slice(None, -1), slice(None, -1))
    period = np.empty((PERIOD, 6, len(x) - 1, len(y) - 1, len(z) - 1))
    for d in range(3):
        high_sl = list(core)
        high_sl[d + 1] = slice(1, None)
        period[:, d] = potential[core] - potential[tuple(high_sl)]
    period[:, 0] -= vector_dot[core]
    period[:, 3] = 0.0
    period[:, 4] = vector[:, :-1, :-1, 1:] - vector[core]
    period[:, 5] = vector[core] - vector[:, :-1, 1:, :-1]

    for idx, (n_step, shift) in enumerate(zip(times_list, shifts, strict=True)):
        x0 = -int(shift) - low
        total[idx] += period[n_step % PERIOD, :, x0 : x0 + nx]
    return total
