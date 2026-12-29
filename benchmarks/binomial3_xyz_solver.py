from __future__ import annotations
import numpy as np
from beam import deposit_charge as cic_deposit_charge, deposit_current as cic_deposit_current
from boundary import E_OFFSETS
from bench_common import Q
from general_matched_solver import (
    DT,
    SHAPE,
    SIGMA_DEFAULT,
    _coefficients_for_links,
    _kx_nodes_general,
    _native_strip,
    _outward,
    _plane,
    cached_lattice_green,
    links_for_layers,
    quad_sections,
)
from pusher import _gather_fields as cic_gather_fields
from static_shift import axis_operator

B3_SHIFTS = ((-1, 0.25), (0, 0.50), (1, 0.25))


def b3_weights_1d(frac: float) -> np.ndarray:
    """Exact 4-point nodal weights at offsets (-1, 0, +1, +2) around floor(p)."""
    return np.array(
        [0.25 * (1.0 - frac), 0.25 * (2.0 - frac), 0.25 * (1.0 + frac), 0.25 * frac],
        dtype=float,
    )


def binomial3_sources(pos: np.ndarray, charge: float = Q):
    """Yield (grid_node_xyz, weighted_charge) over the 4x4x4 = 64 smoothed CIC support."""
    pos = np.asarray(pos, dtype=float)
    base = np.floor(pos).astype(int)
    frac = pos - base
    wx, wy, wz = (b3_weights_1d(frac[d]) for d in range(3))
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                w = charge * wx[ix] * wy[iy] * wz[iz]
                if w != 0.0:
                    yield base + np.array([ix - 1, iy - 1, iz - 1]), float(w)


def deposit_charge_b3(
    rho: np.ndarray, x: np.ndarray, charge: float = 1.0, spacing=1.0, grid_origin=(0.0, 0.0, 0.0)
):
    """Add 3-axis (1/4, 1/2, 1/4) smoothed CIC charge density onto `rho`."""
    h = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    p = (np.asarray(x, dtype=float) - grid_origin) / h
    base = np.floor(p).astype(int)
    if np.any(base - 1 < 0) or np.any(base + 2 >= rho.shape):
        raise ValueError(f"Binomial-3 charge stencil crosses boundary: pos={p}, shape={rho.shape}")
    frac = p - base
    wx, wy, wz = (b3_weights_1d(frac[d]) for d in range(3))
    patch = np.einsum("i,j,k->ijk", wx, wy, wz) * (charge / np.prod(h))
    s = tuple(slice(base[d] - 1, base[d] + 3) for d in range(3))
    rho[s] += patch
    return rho


def _convolve_3d_interior(patch: np.ndarray) -> np.ndarray:
    """Apply (1/4, 1/2, 1/4) along the last 3 axes of a padded patch, shrinking each axis by 2."""
    out = 0.25 * patch[..., :-2, :, :] + 0.50 * patch[..., 1:-1, :, :] + 0.25 * patch[..., 2:, :, :]
    out = 0.25 * out[..., :, :-2, :] + 0.50 * out[..., :, 1:-1, :] + 0.25 * out[..., :, 2:, :]
    out = 0.25 * out[..., :, :, :-2] + 0.50 * out[..., :, :, 1:-1] + 0.25 * out[..., :, :, 2:]
    return out


def deposit_current_b3(
    current: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    dt: float,
    charge: float = 1.0,
    spacing=1.0,
    grid_origin=(0.0, 0.0, 0.0),
):
    """Add exact charge-conserving 3-axis (1/4, 1/2, 1/4) smoothed current onto `current` via local patch."""
    h = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    p0 = (np.asarray(x0, dtype=float) - grid_origin) / h
    p1 = (np.asarray(x1, dtype=float) - grid_origin) / h
    lo = np.floor(np.minimum(p0, p1)).astype(int)
    hi = np.floor(np.maximum(p0, p1)).astype(int) + 2
    if np.any(lo - 1 < 0) or np.any(hi + 1 > current.shape[1:]):
        raise ValueError(
            f"Binomial-3 current stencil crosses boundary: lo={lo}, hi={hi}, shape={current.shape[1:]}"
        )
    raw_lo = lo - 2
    raw_hi = hi + 2
    local_shape = tuple(raw_hi - raw_lo)
    local_raw = np.zeros((3, *local_shape), dtype=float)
    cic_deposit_current(local_raw, p0 - raw_lo, p1 - raw_lo, dt, charge, spacing=1.0)
    if not np.allclose(h, 1.0):
        vol = np.prod(h)
        for d in range(3):
            local_raw[d] *= h[d] / vol
    smoothed = _convolve_3d_interior(local_raw)
    dest = (slice(None), *(slice(lo[d] - 1, hi[d] + 1) for d in range(3)))
    current[dest] += smoothed
    return current


def gather_fields_b3(
    E: np.ndarray, B: np.ndarray, x: np.ndarray, dt: float, h=1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Adjoint-paired 3-axis (1/4, 1/2, 1/4) staggered Yee field gather with time-centered B."""
    x = np.asarray(x, dtype=float)
    spacing = np.broadcast_to(np.asarray(h, dtype=float), (3,))
    pos = x / spacing
    base = np.floor(pos).astype(int)
    lo = base - 2
    hi = base + 5
    if np.any(lo < 0) or np.any(hi > E.shape[1:]):
        e_tot = np.zeros(3)
        b_tot = np.zeros(3)
        for sx, wx in B3_SHIFTS:
            for sy, wy in B3_SHIFTS:
                for sz, wz in B3_SHIFTS:
                    shift = np.array([sx, sy, sz], dtype=float) * spacing
                    ei, bi = cic_gather_fields(E, B, x + shift, dt, spacing)
                    w = wx * wy * wz
                    e_tot += w * ei
                    b_tot += w * bi
        return e_tot, b_tot
    sl = (slice(None), *(slice(lo[d], hi[d]) for d in range(3)))
    e_loc = _convolve_3d_interior(E[sl])
    b_loc = _convolve_3d_interior(B[sl])
    return cic_gather_fields(e_loc, b_loc, x - (lo + 1) * spacing, dt, spacing)


class BorisParticleB3:
    """Relativistic Boris particle using 3-axis (1/4, 1/2, 1/4) gather and charge-conserving current deposition."""

    def __init__(self, x, u_half, charge, mass, guide_b):
        self.x = np.asarray(x, dtype=float).copy()
        self.u = np.asarray(u_half, dtype=float).copy()
        self.charge = float(charge)
        self.mass = float(mass)
        self.guide_b = guide_b if callable(guide_b) else np.asarray(guide_b, dtype=float)

    def current_step(self, E: np.ndarray, B: np.ndarray, dt: float, h=1.0) -> np.ndarray:
        spacing = np.broadcast_to(np.asarray(h, dtype=float), (3,))
        e, b = gather_fields_b3(E, B, self.x, dt, spacing)
        guide = self.guide_b(self.x.copy()) if callable(self.guide_b) else self.guide_b
        half_force = self.charge * dt / (2.0 * self.mass)
        kick = half_force * e
        u_minus = self.u + kick
        rotation = half_force * (b + guide) / np.sqrt(1.0 + np.dot(u_minus, u_minus))
        u_prime = u_minus + np.cross(u_minus, rotation)
        u_plus = u_minus + np.cross(u_prime, 2.0 * rotation / (1.0 + np.dot(rotation, rotation)))
        u_new = u_plus + kick
        x_new = self.x + dt * u_new / np.sqrt(1.0 + np.dot(u_new, u_new))
        current = np.zeros(np.shape(E), dtype=float)
        deposit_current_b3(current, self.x, x_new, dt, self.charge, spacing)
        self.x, self.u = x_new, u_new
        return current


def multi_static_sampler_b3(particles: list[dict], max_extent: int = 96):
    """Exact infinite-lattice Coulomb E sampler for one or more binomial-3 smoothed charges."""
    table = cached_lattice_green(max_extent, 144)
    nodes = []
    for p in particles:
        for node, weight in binomial3_sources(p["pos0"], float(p["q"])):
            nodes.append((node, weight))

    def func(kind: str, c: int, x, y, z):
        if kind == "B":
            return 0.0
        r = [np.rint(a - shift).astype(int) for a, shift in zip((x, y, z), E_OFFSETS[c])]
        out = 0.0
        for node, weight in nodes:
            s = [v - i for v, i in zip(r, node)]
            t = list(s)
            t[c] = t[c] + 1
            out += weight * (table[tuple(abs(v) for v in s)] - table[tuple(abs(v) for v in t)])
        return out

    return func


def exact_field_b3(
    pos: np.ndarray, table: np.ndarray, charge: float = Q, shape=SHAPE
) -> np.ndarray:
    """Exact infinite-lattice static E field on `shape` for a single binomial-3 charge."""
    coords = np.indices(tuple(np.array(shape) + 1))
    phi = np.zeros(coords.shape[1:], dtype=float)
    for source, w in binomial3_sources(pos, charge):
        r = np.abs(coords - source[:, None, None, None])
        phi += w * table[tuple(r)]
    return np.array([-np.diff(phi, axis=d)[: shape[0], : shape[1], : shape[2]] for d in range(3)])


class StaticBoxB3:
    """Exact discrete elliptic solver for six-face stretched static equilibrium under binomial-3 sources."""

    def __init__(
        self, links: np.ndarray, capacities: np.ndarray, shape=SHAPE, centered: bool = True
    ):
        self.layers = len(links)
        self.shape = tuple(shape)
        self.axes = [axis_operator(n, links, capacities, centered) for n in self.shape]
        self.denom = sum(np.ix_(*[axis[0] for axis in self.axes]))
        self.shell = np.ones(self.shape, dtype=bool)
        self.shell[2:-2, 2:-2, 2:-2] = False

    def change(
        self, start: np.ndarray, target: np.ndarray, charge: float = Q
    ) -> tuple[np.ndarray, float]:
        rho = np.zeros_like(self.denom)
        for pos, sign in [(start, -1.0), (target, 1.0)]:
            for node, w in binomial3_sources(pos, charge):
                rho[tuple(node + self.layers - 1)] += sign * w
        basis = [axis[1] for axis in self.axes]
        dual = [v.T @ m for _, v, m, _ in self.axes]
        coeff = np.einsum("ai,bj,ck,ijk->abc", *dual, rho, optimize=True)
        phi = np.einsum("ia,jb,kc,abc->ijk", *basis, coeff / self.denom, optimize=True)
        residual = -rho.copy()
        for d, (_, _, mass, stiffness) in enumerate(self.axes):
            axis_values = np.moveaxis(phi, d, 0)
            term = np.linalg.solve(mass, stiffness @ axis_values.reshape(len(mass), -1))
            residual += np.moveaxis(term.reshape(axis_values.shape), 0, d)
        resnorm = float(np.linalg.norm(residual) / np.linalg.norm(rho))
        low = [slice(self.layers - 1, self.layers - 1 + n) for n in self.shape]
        electric = np.zeros((3, *self.shape))
        for d in range(3):
            high = low.copy()
            high[d] = slice(high[d].start + 1, high[d].stop + 1)
            electric[d] = phi[tuple(low)] - phi[tuple(high)]
        return electric[:, self.shell], resnorm


def build_pure_static_open_arrays_b3(
    particles: list[dict], layers: int = 12, shape=SHAPE
) -> tuple[dict, np.ndarray]:
    full = tuple(n + 2 * layers for n in shape)
    arrays = {name: np.zeros((3, *full)) for name in ("E", "B")}
    for i in range(3):
        for d in range(3):
            if i != d:
                width = (layers, *(n for a, n in enumerate(full) if a != d))
                for side in (0, 1):
                    for family in ("far", "ha", "hd"):
                        arrays[f"{family}_{i}_{d}_{side}"] = np.zeros(width)
    sampler = multi_static_sampler_b3(particles, max_extent=max(shape) + 2 * layers + 12)
    for i, offsets in enumerate(E_OFFSETS):
        axes = [np.arange(-layers, n + layers) + h for n, h in zip(shape, offsets)]
        arrays["E"][i] = sampler("E", i, *np.ix_(*axes))

    halo = 2
    frame = np.zeros((6, *(n + 2 * halo for n in shape)))
    for i, offsets in enumerate(E_OFFSETS):
        axes = [np.arange(-halo, n + halo) + h for n, h in zip(shape, offsets)]
        frame[i] = sampler("E", i, *np.ix_(*axes))
    return arrays, frame


def _deposit_period_1d_raw(
    pos0: np.ndarray, q_val: float, m_shift: int, n_period: int, dt: float = DT
):
    pad_left = 4 if pos0[0] < 2.0 else 0
    x_eff = pos0.copy()
    x_eff[0] += pad_left
    nx_alloc = int(np.ceil(x_eff[0])) + abs(m_shift) + 12
    ny_alloc = int(np.ceil(x_eff[1])) + 8
    nz_alloc = int(np.ceil(x_eff[2])) + 8
    temp_shape = (nx_alloc, ny_alloc, nz_alloc)
    rho, current = [], []
    for n in range(n_period):
        x_n = x_eff + np.array([n * m_shift / n_period, 0.0, 0.0])
        x_next = x_eff + np.array([(n + 1) * m_shift / n_period, 0.0, 0.0])
        r = np.zeros(temp_shape)
        j = np.zeros((3, *temp_shape))
        cic_deposit_charge(r, x_n, q_val)
        cic_deposit_current(j, x_n, x_next, dt, q_val)
        rho.append(r.sum(axis=(1, 2)))
        current.append(j[0].sum(axis=(1, 2)))
    coords = np.arange(nx_alloc) - pad_left
    return np.array(rho), np.array(current), coords


def _complex_plane_1d(ks_complex: np.ndarray | float, size: int, L_cur: int, stretch: np.ndarray):
    """Evaluate 1D stretched modal basis along a complex wavenumber contour (analytic w^{-1} = exp(-i*k))."""
    ks_c = np.atleast_1d(np.asarray(ks_complex, dtype=complex))
    n = np.exp(1j * ks_c[:, None] * np.arange(-L_cur, size + L_cur + 1))
    h = n.copy()
    r_pos = np.exp(1j * ks_c)
    r_neg = np.exp(-1j * ks_c)
    if stretch.ndim == 1:
        low, edge_low = _outward(r_neg, stretch)
        high, edge_high = _outward(r_pos, stretch)
    else:
        a = (stretch - 1.0) / (stretch + 1.0)
        div_l = 1.0 - a * r_neg[None, :]
        nl = np.vstack(
            (
                np.ones((1, len(ks_c)), dtype=complex),
                np.cumprod((r_neg[None, :] - a) / div_l, axis=0),
            )
        )
        el = nl[:-1] * (1.0 - a) / div_l
        low, edge_low = nl.T, el.T

        div_h = 1.0 - a * r_pos[None, :]
        nh = np.vstack(
            (
                np.ones((1, len(ks_c)), dtype=complex),
                np.cumprod((r_pos[None, :] - a) / div_h, axis=0),
            )
        )
        eh = nh[:-1] * (1.0 - a) / div_h
        high, edge_high = nh.T, eh.T

    upper = np.exp(1j * ks_c * size)[:, None]
    n[:, :L_cur] = low[:, L_cur:0:-1]
    h[:, :L_cur] = edge_low[:, ::-1] * r_neg[:, None]
    n[:, L_cur + size :] = high * upper
    h[:, L_cur + size : L_cur + size + L_cur] = edge_high * upper
    return n, h


def _causal_root_and_den(p_complex: np.ndarray, theta: np.ndarray | float):
    """Select unique causal normal root |R| <= 1 and denominator R^{-1} - R off the real cut [-4, 0]."""
    p_arr = np.asarray(p_complex, dtype=complex)
    disc = np.sqrt(p_arr * (p_arr + 4.0))
    r1 = 0.5 * (2.0 + p_arr - disc)
    r2 = 0.5 * (2.0 + p_arr + disc)
    use_r1 = np.abs(r1) < np.abs(r2)
    tie = np.isclose(np.abs(r1), np.abs(r2), rtol=0.0, atol=1.0e-14)
    if np.any(tie):
        sgn = np.sign(np.sin(np.real(theta)))
        if np.ndim(sgn) == 0:
            sgn = np.full(p_arr.shape, sgn)
        use_r1 = np.where(tie, (np.imag(r1) * sgn) >= (np.imag(r2) * sgn), use_r1)
    root = np.where(use_r1, r1, r2)
    den = (1.0 / root) - root
    return root, den


def _transverse_open_b3(
    k: float, theta: float, stretch: np.ndarray, order: int, pos0: np.ndarray, shape, L_cur: int
):
    eta_y = min(0.16, 2.2 / max(shape[1], 12))
    u_pos, wy = quad_sections([0.0, 0.06, 0.35, np.pi], order)
    u_all = np.r_[u_pos, -u_pos]
    w_u_all = np.tile(wy / 2.0, 2)

    s_th = float(np.sign(np.sin(theta))) if abs(np.sin(theta)) > 1.0e-14 else 0.0
    if s_th == 0.0:
        ky = u_all.astype(complex)
        jac = np.ones_like(ky)
    else:
        prof = np.sin(u_all) * (1.0 + 0.5 * np.cos(u_all))
        dprof = np.cos(u_all) * (1.0 + 0.5 * np.cos(u_all)) - 0.5 * np.sin(u_all) ** 2
        ky = u_all - 1j * (eta_y * s_th) * prof
        jac = 1.0 - 1j * (eta_y * s_th) * dprof

    p = 4.0 * np.sin(k / 2.0) ** 2 + 4.0 * np.sin(ky / 2.0) ** 2 - 16.0 * np.sin(theta / 2.0) ** 2
    root, den = _causal_root_and_den(p, theta)

    iy, iz = np.floor(pos0[1:]).astype(int)
    fy, fz = pos0[1:] - [iy, iz]
    by_factor = np.cos(ky / 2.0) ** 2
    weights = (
        w_u_all
        * jac
        * by_factor
        * ((1.0 - fy) * np.exp(-1j * iy * ky) + fy * np.exp(-1j * (iy + 1) * ky))
        / den
    )

    yn, yh = _complex_plane_1d(ky, shape[1], L_cur, stretch)
    yg = (np.exp(1j * ky) - 1.0)[:, None] * yh
    zaxis = np.arange(-L_cur, shape[2] + L_cur + 1)
    wz4 = b3_weights_1d(fz)
    zn = sum(wz4[s] * (root[:, None] ** np.abs(zaxis - (iz + s - 1))) for s in range(4))

    extended, _ = _outward(root, stretch)
    zn[:, :L_cur] = zn[:, L_cur : L_cur + 1] * extended[:, L_cur:0:-1]
    zn[:, L_cur + shape[2] :] = zn[:, L_cur + shape[2] : L_cur + shape[2] + 1] * extended
    zg = np.zeros_like(zn)
    zg[:, :-1] = np.diff(zn, axis=1)
    zg[:, :L_cur] /= stretch[::-1]
    zg[:, L_cur + shape[2] : -1] /= stretch

    ywn = yn.T * weights
    yz = ywn @ zn
    gyz = (yg.T * weights) @ zn
    ygz = ywn @ zg
    lyyz = (ywn * (-4.0 * np.sin(ky / 2.0) ** 2)) @ zn
    yzzl = (ywn * p) @ zn
    return yz, gyz, ygz, lyyz, yzzl


def build_open_state_b3(
    particles: list[dict],
    layers: int = 12,
    order: int = 192,
    shape=SHAPE,
    sigma: float = SIGMA_DEFAULT,
    dt: float = DT,
    step: int = 0,
    links_override: np.ndarray | None = None,
    alpha_override: np.ndarray | None = None,
    strength_override: np.ndarray | None = None,
    coeff_hook=None,
) -> dict[str, np.ndarray]:
    """Superpose open six-face stretched retarded states under 3-axis (1/4, 1/2, 1/4) smoothing."""
    links = (
        links_for_layers(layers)[0]
        if links_override is None
        else np.asarray(links_override, dtype=float)
    )
    full = tuple(n + 2 * layers for n in shape)
    crop = (slice(None, -1),) * 3

    result = {name: np.zeros((3, *full)) for name in ("E", "B")}
    for i in range(3):
        for d in range(3):
            if i != d:
                width = (layers, *(n for a, n in enumerate(full) if a != d))
                for side in (0, 1):
                    for family in ("far", "ha", "hd"):
                        result[f"{family}_{i}_{d}_{side}"] = np.zeros(width)

    def coeff_fn(th: float):
        if coeff_hook is not None:
            return coeff_hook(th, links, sigma, dt)
        if alpha_override is None and strength_override is None:
            return _coefficients_for_links(th, links, sigma, dt)
        drive = np.asarray(strength_override, dtype=float)
        alpha = np.asarray(alpha_override, dtype=float)
        da = dt / (2.0 + dt * alpha)
        dd = dt / (2.0 + dt * (alpha + drive))
        ta, td = 1.0 - 2.0 * da * alpha, 1.0 - 2.0 * dd * (alpha + drive)
        increment = np.expm1(-1j * th)
        stretch = np.where(
            drive == 0.0, 1.0 + 0.0j, 1.0 + drive / (alpha - 2j * np.tan(th / 2.0) / dt)
        )
        return (
            stretch,
            -drive * dd / (increment + 1.0 - td),
            drive * da * (1.0 + ta) / (increment + 1.0 - ta),
            -0.25 * drive * dd * (1.0 + td) / (increment + 1.0 - td),
        )

    for p in particles:
        pos0 = np.asarray(p["pos0"], dtype=float)
        q_val = float(p["q"])
        m_shift = int(p["m_shift"])
        n_period = int(p["n_period"])
        rho_all, j_all, cells = _deposit_period_1d_raw(pos0, q_val, m_shift, n_period, dt)
        phases = np.arange(n_period)

        for ell in (*range(n_period), -1):
            frozen = ell == -1
            kxs, wx = (
                quad_sections([0.0, np.pi], order)
                if frozen
                else _kx_nodes_general(ell, m_shift, n_period, order)
            )
            for k, weight in zip(kxs, wx):
                theta = 0.0 if frozen else (m_shift * k + 2.0 * np.pi * ell) / n_period
                stretch, far, ha, hd = coeff_fn(theta)
                spatial = np.exp(-1j * k * cells)
                harmonic = np.exp(1j * theta * phases) / n_period
                bx_factor = np.cos(k / 2.0) ** 2
                charge = bx_factor * (
                    rho_all[0] @ spatial if frozen else harmonic @ (rho_all @ spatial)
                )
                current = 0.0 if frozen else bx_factor * (harmonic @ (j_all @ spatial))
                time_w = (-1.0 if frozen else np.exp(-1j * step * theta)) * weight
                yz, gyz, ygz, lyyz, yzzl = _transverse_open_b3(
                    k, theta, stretch, order, pos0, shape, layers
                )
                xn, xh = [a[0] for a in _plane(k, shape[0], layers, stretch)]
                dx, dmx = np.expm1(1j * k), -np.expm1(-1j * k)
                ex = (xh * time_w * (-dx * charge + np.expm1(1j * theta) * current / dt))[
                    :, None, None
                ] * yz[None, :, :]
                ey = (-xn * time_w * charge)[:, None, None] * gyz[None, :, :]
                ez = (-xn * time_w * charge)[:, None, None] * ygz[None, :, :]
                electric = (ex, ey, ez)
                for i, arr in enumerate(electric):
                    result["E"][i] += arr[crop].real
                currents = xh * time_w * current
                if not frozen:
                    w = np.exp(1j * theta)
                    result["B"][1] += ((w * currents)[:, None, None] * ygz[None, :, :])[crop].real
                    result["B"][2] += ((-w * currents)[:, None, None] * gyz[None, :, :])[crop].real
                    ux = xn * time_w * current * dmx
                    derivatives = {
                        (0, 1): (-currents)[:, None, None] * lyyz[None, :, :],
                        (0, 2): currents[:, None, None] * yzzl[None, :, :],
                        (1, 0): (-ux)[:, None, None] * gyz[None, :, :],
                        (2, 0): ux[:, None, None] * ygz[None, :, :],
                    }
                    for (i, d), arr in derivatives.items():
                        for side in (0, 1):
                            u = _native_strip(arr, d, side, shape, layers, nodes=True)
                            result[f"ha_{i}_{d}_{side}"] += (
                                (ha * 0.5)[:, None, None] * (u[1:] + u[:-1])
                            ).real
                            result[f"hd_{i}_{d}_{side}"] += (
                                hd[:, None, None] * np.diff(u, axis=0)
                            ).real
                for i in range(3):
                    for d in range(3):
                        if d == i:
                            continue
                        raw = np.diff(electric[3 - i - d], axis=d)
                        for side in (0, 1):
                            coeff = far[::-1] if side == 0 else far
                            result[f"far_{i}_{d}_{side}"] += (
                                coeff[:, None, None] * _native_strip(raw, d, side, shape, layers)
                            ).real

    max_extent = max(shape) + 2 * layers + 12
    sampler = multi_static_sampler_b3(particles, max_extent=max_extent)
    for i, offsets in enumerate(E_OFFSETS):
        axes = [np.arange(-layers, n + layers) + h for n, h in zip(shape, offsets)]
        result["E"][i] += sampler("E", i, *np.ix_(*axes))
    return result


def infinite_lattice_straight_history_b3(
    particles: list[dict],
    times: range | list[int],
    halo: int = 7,
    order: int = 128,
    shape=SHAPE,
    dt: float = DT,
) -> np.ndarray:
    """Exact infinite-lattice retarded straight-motion fields (E^n, B^{n-1/2}) under 3-axis binomial-3 shape."""
    times_list = list(times)
    nx, ny, nz = [n + 2 * halo for n in shape]
    total = np.zeros((len(times_list), 6, nx, ny, nz), dtype=float)

    for p in particles:
        pos0 = np.asarray(p["pos0"], dtype=float)
        q_val = float(p["q"])
        m_shift = int(p["m_shift"])
        n_period = int(p["n_period"])

        shifts = np.array([m_shift * (t // n_period) for t in times_list])
        low, high = -int(max(shifts)), -int(min(shifts))
        ext_shape = (shape[0] + high - low, shape[1], shape[2])
        origin = (low, 0, 0)

        axes = [np.arange(lo - halo, lo + size + halo + 1) for lo, size in zip(origin, ext_shape)]
        x, y, z = axes
        rho, jx, coords = _deposit_period_1d_raw(pos0, q_val, m_shift, n_period, dt)
        phase = np.arange(n_period)
        steps_mod = np.arange(n_period, dtype=int)
        pshape = (n_period, len(x), len(y), len(z))
        potential = np.zeros(pshape)
        vector = np.zeros(pshape)
        vector_dot = np.zeros(pshape)

        iy, iz = np.floor(pos0[1:]).astype(int)
        fy, fz = pos0[1:] - [iy, iz]
        wz4 = b3_weights_1d(fz)

        for ell in range(n_period):
            kx, wx = _kx_nodes_general(ell, m_shift, n_period, order)
            theta = (m_shift * kx + 2.0 * np.pi * ell) / n_period
            phase_x = np.exp(-1j * np.outer(coords, kx))
            phase_t = np.exp(1j * np.outer(phase, theta))
            bx_factor = np.cos(kx / 2.0) ** 2
            coeff_phi = bx_factor * (phase_t * (rho @ phase_x)).mean(axis=0)
            coeff_a = bx_factor * (phase_t * (jx @ phase_x)).mean(axis=0)

            yz_rows = []
            for k_val, th_val in zip(kx, theta):
                offset = 4.0 * np.sin(k_val / 2.0) ** 2 - 16.0 * np.sin(th_val / 2.0) ** 2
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
                        distance[level] = (
                            4.0 * np.sin((abs(ky) + orig) / 2.0) * np.sin((abs(ky) - orig) / 2.0)
                        )
                    elif offset + 4.0 <= level:
                        distance[level] = (offset + 4.0 - level) - 4.0 * np.cos(ky / 2.0) ** 2
                    else:
                        distance[level] = (offset - level) + 4.0 * np.sin(ky / 2.0) ** 2
                pval, p4 = distance[0.0], distance[-4.0]
                ev = (pval > 0.0) | (p4 < 0.0)
                denom = np.empty_like(pval, dtype=complex)
                denom[ev] = np.sign(pval[ev] + 2.0) * np.sqrt(pval[ev] * p4[ev])
                denom[~ev] = -1j * np.sign(np.sin(th_val)) * np.sqrt(-pval[~ev] * p4[~ev])
                root = 2.0 / (2.0 + pval + denom)
                by_factor = np.cos(ky / 2.0) ** 2
                yweight = (
                    (1.0 - fy) * np.cos((y[:, None] - iy) * ky)
                    + fy * np.cos((y[:, None] - iy - 1) * ky)
                ) * (wy * by_factor)
                zweight = sum(
                    wz4[s] * (root[:, None] ** np.abs(z - (iz + s - 1))) for s in range(4)
                )
                yz_rows.append((yweight @ (zweight / denom[:, None])).ravel())
            yz = np.stack(yz_rows)
            base = (
                np.exp(-1j * steps_mod[:, None, None] * theta + 1j * x[None, :, None] * kx) * wx
            ).reshape(-1, len(kx))
            for target_arr, coeff in (
                (potential, coeff_phi),
                (vector, coeff_a * np.exp(1j * theta)),
                (vector_dot, coeff_a * (-np.expm1(1j * theta)) / dt),
            ):
                target_arr += ((base * coeff) @ yz).real.reshape(pshape)

        core = (slice(None), slice(None, -1), slice(None, -1), slice(None, -1))
        period = np.empty((n_period, 6, len(x) - 1, len(y) - 1, len(z) - 1))
        for d in range(3):
            high_sl = list(core)
            high_sl[d + 1] = slice(1, None)
            period[:, d] = potential[core] - potential[tuple(high_sl)]
        period[:, 0] -= vector_dot[core]
        period[:, 3] = 0.0
        period[:, 4] = vector[:, :-1, :-1, 1:] - vector[core]
        period[:, 5] = vector[core] - vector[:, :-1, 1:, :-1]

        for idx, (n_step, shift) in enumerate(zip(times_list, shifts)):
            x0 = -int(shift) - low
            total[idx] += period[n_step % n_period, :, x0 : x0 + nx]

    return total
