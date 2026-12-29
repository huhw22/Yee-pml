"""One-time six-face loading for the 0.30c straight prehistory."""

import numpy as np

from ._spectrum import (
    DT,
    PERIOD,
    SHIFT,
    _kx_nodes,
    _period,
    _transverse_nodes,
    quad_sections,
    vacuum_history,
)
from .initial import static_box
from .layer import profile
from .particles import _weights, deposit_charge


def _outward(r: np.ndarray, stretch: np.ndarray):
    a = ((stretch - 1.0) / (stretch + 1.0))[:, None]
    divisor = 1.0 - a * r
    nodes = np.vstack((np.ones(r.shape), np.cumprod((r - a) / divisor, axis=0)))
    edges = nodes[:-1] * (1.0 - a) / divisor
    return nodes.T, edges.T


def _plane(ks_complex: np.ndarray | float, size: int, layers: int, stretch: np.ndarray):
    """Return integer and staggered continuation factors along x or y."""
    ks_c = np.atleast_1d(np.asarray(ks_complex, dtype=complex))
    n = np.exp(1j * ks_c[:, None] * np.arange(-layers, size + layers + 1))
    h = n.copy()
    r_pos = np.exp(1j * ks_c)
    r_neg = np.exp(-1j * ks_c)
    low, edge_low = _outward(r_neg, stretch)
    high, edge_high = _outward(r_pos, stretch)
    upper = np.exp(1j * ks_c * size)[:, None]
    n[:, :layers] = low[:, layers:0:-1]
    h[:, :layers] = edge_low[:, ::-1] * r_neg[:, None]
    n[:, layers + size :] = high * upper
    h[:, layers + size : layers + size + layers] = edge_high * upper
    return n, h


def _transverse(k, theta, stretch, order, pos0, shape, layers):
    """Extend both signs of the transverse Fourier basis through the layer."""
    positive, weights, p, root, den = _transverse_nodes(k, theta, order)
    ky = np.r_[positive, -positive]
    p, root, den = (np.tile(v, 2) for v in (p, root, den))
    measure = np.tile(weights / 2, 2)

    iy, iz = np.floor(pos0[1:]).astype(int)
    fy, fz = pos0[1:] - [iy, iz]
    by_factor = np.cos(ky / 2.0) ** 2
    weights = (
        measure
        * by_factor
        * ((1.0 - fy) * np.exp(-1j * iy * ky) + fy * np.exp(-1j * (iy + 1) * ky))
        / den
    )

    yn, yh = _plane(ky, shape[1], layers, stretch)
    yg = np.expm1(1j * ky)[:, None] * yh
    zaxis = np.arange(-layers, shape[2] + layers + 1)
    wz4 = _weights(fz)
    zn = sum(wz4[s] * (root[:, None] ** np.abs(zaxis - (iz + s - 1))) for s in range(4))

    extended, _ = _outward(root, stretch)
    zn[:, :layers] = zn[:, layers : layers + 1] * extended[:, layers:0:-1]
    zn[:, layers + shape[2] :] = zn[:, layers + shape[2] : layers + shape[2] + 1] * extended
    zg = np.zeros_like(zn)
    zg[:, :-1] = np.diff(zn, axis=1)
    zg[:, :layers] /= stretch[::-1]
    zg[:, layers + shape[2] : -1] /= stretch

    ywn = yn.T * weights
    yz = ywn @ zn
    gyz = (yg.T * weights) @ zn
    ygz = ywn @ zg
    lyyz = (ywn * (-4.0 * np.sin(ky / 2.0) ** 2)) @ zn
    yzzl = (ywn * p) @ zn
    return yz, gyz, ygz, lyyz, yzzl


def _load_mode(box, electric, derivatives, z):
    """Accumulate one Fourier mode. Input differences precede the outer PEC."""
    crop = (slice(None, -1),) * 3
    chain = box.layer.chain
    # Closed causal sums g/(z-b) for the two distinct pole locations.
    far = ((1 + chain.be) * chain.ce / (z - chain.be))[:, None, None]
    plus = ((1 + chain.bp) * chain.cp / (z - chain.bp))[:, None, None]
    for i in range(3):
        box.E_full[i][crop] += electric[i][crop].real
        for d in range(3):
            if d == i:
                continue
            raw = np.diff(electric[3 - i - d], axis=d)
            section = list(crop)
            section[d] = slice(None)
            raw = raw[tuple(section)]
            for side in (0, 1):
                h_e, h_plus, h_minus = box.layer._strips[3 - i - d, d, side]
                h_e += (far * box.layer._strip(raw, d, side, True)).real
                if (i, d) in derivatives:
                    nodes = np.moveaxis(derivatives[i, d][tuple(section)], d, 0)
                    # Nodes 1..L in outward order drive the lossy links 2..L.
                    u = nodes[-box.layers :] if side else nodes[: box.layers][::-1]
                    h_plus += (0.5 * plus * (u[1:] + u[:-1])).real
                    h_minus += (0.25 * far * (u[1:] - u[:-1])).real


def _extend(box, position, charge, order):
    """Add T(E_hist) - T_0(E_G), T(B_hist) and all three history registers."""
    crop = (slice(None, -1),) * 3
    layers = box.layers
    _, sigma, alpha = profile(layers)
    rho, jx, cells = _period(position, charge)
    phases = np.arange(PERIOD)
    for ell in (*range(PERIOD), -1):
        static_mode = ell == -1  # subtract the stretched static solution once
        if static_mode:
            ks, weights = quad_sections([0.0, np.pi], order)
        else:
            ks, weights = _kx_nodes(ell, order)
        for k, weight in zip(ks, weights, strict=True):
            theta = 0.0 if static_mode else (SHIFT * k + 2 * np.pi * ell) / PERIOD
            z = np.exp(-1j * theta)
            stretch = 1 + sigma / (alpha - 2j * np.tan(theta / 2) / DT)
            spatial = np.exp(-1j * k * cells) * np.cos(k / 2) ** 2
            harmonic = np.exp(1j * theta * phases) / PERIOD
            density = rho[0] @ spatial if static_mode else harmonic @ (rho @ spatial)
            current = 0.0 if static_mode else harmonic @ (jx @ spatial)
            weight = -weight if static_mode else weight

            yz, gyz, ygz, lyyz, yzzl = _transverse(
                k, theta, stretch, order, position, box.shape, layers
            )
            xn, xh = (v[0] for v in _plane(k, box.shape[0], layers, stretch))
            dx, dmx = np.expm1(1j * k), -np.expm1(-1j * k)
            electric = (
                (xh * weight * (-dx * density + np.expm1(1j * theta) * current / DT))[:, None, None]
                * yz,
                (-xn * weight * density)[:, None, None] * gyz,
                (-xn * weight * density)[:, None, None] * ygz,
            )
            derivatives = {}
            if not static_mode:
                j = (xh * weight * current)[:, None, None]
                j_dx = (xn * weight * current * dmx)[:, None, None]
                # B is at -1/2. The corrected differences use B at +1/2.
                box.B_full[1][crop] += ((j / z) * ygz)[crop].real
                box.B_full[2][crop] -= ((j / z) * gyz)[crop].real
                derivatives = {
                    (0, 1): -j * lyyz,
                    (0, 2): j * yzzl,
                    (1, 0): -j_dx * gyz,
                    (2, 0): j_dx * ygz,
                }
            _load_mode(box, electric, derivatives, z)


def _restore_physical(box, frame):
    """Restore the prescribed staggered fields and close the normal fluxes."""
    core = (slice(1, -1),) * 3
    box.E[:] = frame[(slice(None, 3), *core)]
    box.B[:] = frame[(slice(3, None), *core)]
    _, defect = box.divergences()
    count = np.zeros(box.shape, dtype=int)
    for d in range(3):
        np.moveaxis(count, d, 0)[-1] += 1
    for d in range(3):
        low, high, sample = list(box.layer.physical[1:]), list(box.layer.physical[1:]), list(core)
        low[d], high[d], sample[d] = box.layers - 1, box.layers + box.shape[d], 0
        box.E_full[(d, *low)] = frame[(d, *sample)]
        # Split the correction equally at high-side edges and corners.
        box.B_full[(d, *high)] -= np.moveaxis(defect, d, 0)[-1] / np.moveaxis(count, d, 0)[-1]


def straight_box(
    shape, position, charge, *, layers=12, order=192, vacuum_order=144, backend="numpy"
):
    """Start a single smoothed charge with +0.30c prehistory and dt=0.5.

    The two quadrature orders control material extension and the physical
    vacuum frame respectively. No future trajectory or fields are required.
    """
    position = np.asarray(position, dtype=float)
    rho = np.zeros(shape)
    deposit_charge(rho, position, charge)
    box = static_box(rho, layers=layers, dt=DT, backend=backend)
    frame = vacuum_history(shape, position, charge, [0], order=vacuum_order)[0]
    _extend(box, position, charge, order)
    box.layer.restore_pec(box.E_full)
    _restore_physical(box, frame)
    return box
