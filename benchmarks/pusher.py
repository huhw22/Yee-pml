import numpy as np


def _cell_patch(position_cells, offset, shape, forward_axes=()):
    lattice = position_cells - offset
    base = np.floor(lattice).astype(int)
    end = base + 1
    for axis in forward_axes:
        end[axis] += 1
    if np.any(base < 0) or np.any(end >= shape):
        raise ValueError("Boris particle's Yee gather crosses the physical boundary")
    f = lattice - base
    weights = np.einsum("i,j,k->ijk", (1.0 - f[0], f[0]), (1.0 - f[1], f[1]), (1.0 - f[2], f[2]))
    return base, weights


def _patch(base):
    return tuple(slice(i, i + 2) for i in base)


def _gather_fields(E, B, x, dt, h):
    """CIC interpolation at x; each B grid sample is centered to E's time."""
    shape = np.asarray(E[0].shape)
    e, b = np.zeros(3), np.zeros(3)
    basis = np.eye(3, dtype=int)
    for axis in range(3):
        j, k = (axis + 1) % 3, (axis + 2) % 3
        e_offset = 0.5 * basis[axis]
        eb, ew = _cell_patch(x / h, e_offset, shape)
        e[axis] = np.sum(ew * E[axis][_patch(eb)])
        bb, bw = _cell_patch(x / h, 0.5 - e_offset, shape, (j, k))
        center = _patch(bb)
        curl = (E[k][_patch(bb + basis[j])] - E[k][center]) / h[j] - (
            E[j][_patch(bb + basis[k])] - E[j][center]
        ) / h[k]
        b[axis] = np.sum(bw * (B[axis][center] - 0.5 * dt * curl))
    return e, b
