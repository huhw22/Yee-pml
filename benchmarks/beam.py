import numpy as np


def _mesh_spacing(spacing):
    h = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    if np.any(h <= 0.0) or not np.all(np.isfinite(h)):
        raise ValueError("spacing must be positive")
    return h


def _inside(base, shape):
    if np.any(base < 0) or np.any(base + 1 >= shape):
        raise ValueError("charge stencil reaches outside deposition arrays")


def deposit_charge(rho, x, charge=1.0, spacing=1.0, grid_origin=(0.0, 0.0, 0.0)):
    """Add a CIC particle charge density to rho."""
    h = _mesh_spacing(spacing)
    p = (np.asarray(x, dtype=float) - grid_origin) / h
    base = np.floor(p).astype(int)
    _inside(base, rho.shape)
    frac = p - base
    weights = np.stack((1.0 - frac, frac))
    for i, j, k in np.ndindex(2, 2, 2):
        rho[tuple(base + (i, j, k))] += (
            charge * weights[i, 0] * weights[j, 1] * weights[k, 2] / np.prod(h)
        )
    return rho


def deposit_current(current, x0, x1, dt, charge=1.0, spacing=1.0, grid_origin=(0.0, 0.0, 0.0)):
    """Add the time-averaged charge-conserving CIC current on one chord.

    Split at all mesh crossings. Within one cell the transverse CIC product
    is quadratic along the chord, so its exact integral supplies each edge
    current. Nodal charge change equals minus dt times the Yee divergence.
    """
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive")
    h = _mesh_spacing(spacing)
    start = (np.asarray(x0, dtype=float) - grid_origin) / h
    end = (np.asarray(x1, dtype=float) - grid_origin) / h
    step = end - start
    cuts = [0.0, 1.0]
    for axis in range(3):
        if step[axis] != 0.0:
            lower, upper = sorted((start[axis], end[axis]))
            for plane in range(int(np.floor(lower)) + 1, int(np.ceil(upper))):
                cuts.append((plane - start[axis]) / step[axis])
    cuts = np.unique(cuts)
    volume = np.prod(h)
    for a, b in zip(cuts[:-1], cuts[1:]):
        left, right = start + a * step, start + b * step
        base = np.floor(0.5 * (left + right)).astype(int)
        _inside(base, current[0].shape)
        wleft = np.stack((1.0 - (left - base), left - base))
        dw = np.stack((left - right, right - left))
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            scale = charge * (right[axis] - left[axis]) * h[axis] / (dt * volume)
            for k, l in np.ndindex(2, 2):
                index = base.copy()
                index[u] += k
                index[v] += l
                wu, wv = wleft[k, u], wleft[l, v]
                du, dv = dw[k, u], dw[l, v]
                weight = wu * wv + (du * wv + wu * dv) / 2.0 + du * dv / 3.0
                current[axis][tuple(index)] += scale * weight
    return current
