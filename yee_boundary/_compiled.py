"""Optional single-threaded kernels for one face and one polarization.

raw has axes (before, normal, after), a view of the Cartesian difference.
Histories have axes (outward depth, before, after). The low face runs in
the negative index direction. Both faces use positive Cartesian differences.
"""

from numba import njit


@njit
def faraday_strip(raw, start, direction, he, direct, b, g):
    for u in range(raw.shape[0]):
        for j in range(he.shape[0]):
            k = start + direction * j
            for v in range(raw.shape[2]):
                value = raw[u, k, v]
                raw[u, k, v] = direct[j] * value + he[j, u, v]
                he[j, u, v] = b[j] * he[j, u, v] + g[j] * value


@njit
def ampere_strip(raw, start, direction, hp, hm, lower, inv, bp, gp, b, gm):
    m = hp.shape[0]
    for u in range(raw.shape[0]):
        # Link 1 is lossless. Interior nodes share one half-weight per pair.
        for v in range(raw.shape[2]):
            raw[u, start, v] = raw[u, start, v] - 0.5 * hp[0, u, v] + hm[0, u, v]
        for j in range(1, m):
            k = start + direction * j
            for v in range(raw.shape[2]):
                common = 0.5 * (hp[j - 1, u, v] + hp[j, u, v])
                differential = hm[j - 1, u, v] - hm[j, u, v]
                rhs = raw[u, k, v] - common - differential
                raw[u, k, v] = rhs - lower[j - 1] * raw[u, k - direction, v]
        # The corrected right neighbor is already available in the backward sweep.
        for j in range(m - 1, -1, -1):
            k = start + direction * j
            for v in range(raw.shape[2]):
                value = inv[j] * raw[u, k, v]
                right = 0.0
                if j < m - 1:
                    right = raw[u, k + direction, v]
                    value -= lower[j] * right
                raw[u, k, v] = value
                hp[j, u, v] = bp[j] * hp[j, u, v] + gp[j] * (value + right)
                hm[j, u, v] = b[j] * hm[j, u, v] + gm[j] * (right - value)


def apply_strip(diff, axis, side, forward, state, chain):
    """Apply one oriented strip without reordering the Cartesian grid."""
    x, y, z = diff.shape
    before, depth, after = ((1, x, y * z), (x, y, z), (x * y, z, 1))[axis]
    raw = diff.reshape(before, depth, after)
    m = chain.layers - 1
    he, hp, hm = state.reshape(3, m, before, after)
    # At the low wall the first backward difference is on node 1.
    start = depth - m if side else (m - 1 if forward else m)
    step = 1 if side else -1
    if forward:
        faraday_strip(raw, start, step, he, chain.direct, chain.be, chain.ge)
    else:
        ampere_strip(
            raw,
            start,
            step,
            hp,
            hm,
            chain.lower,
            chain.inv_diag,
            chain.bp,
            chain.gp,
            chain.be,
            chain.gm,
        )
