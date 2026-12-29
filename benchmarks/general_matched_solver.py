from __future__ import annotations
import copy
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from bench_common import DT, SHAPE
from bench_fluxlift import FluxLift
from boundary import _Block
from history_load import region, restore_physical
from bulk import snapshot
from lattice_static import lattice_green
from yee_native_coupling import divergence

SIGMA_DEFAULT = 2.0 * np.sqrt(3.0)
K_BOUNDS = np.array([0.01, np.sqrt(8.0)])


def links_for_layers(layers: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (links, dual_capacities) of length L and L-1 using geometric midpoints of V_0(K_t)."""
    if layers < 2:
        raise ValueError("layers must be >= 2")
    edges = np.geomspace(*(K_BOUNDS / np.sqrt(4.0 + K_BOUNDS**2)), layers)
    centers = np.sqrt(edges[:-1] * edges[1:])
    links = np.r_[1.0, 1.0 / centers[::-1]]
    dual = 0.5 * (links[1:] + links[:-1])
    return links, dual


def layer_parameters(
    links: np.ndarray, sigma: float = SIGMA_DEFAULT
) -> tuple[np.ndarray, np.ndarray]:
    excess = links - 1.0
    alpha = np.divide(sigma, excess, out=np.ones_like(excess), where=excess > 1.0e-10)
    strength = np.where(excess > 1.0e-10, sigma, 0.0)
    return strength, alpha


def bilinear_pole(rate: np.ndarray, dt: float = DT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    direct = dt / (2.0 + dt * rate)
    before = (2.0 - dt * rate) / (2.0 + dt * rate)
    return direct, before, direct * (1.0 + before)


def cfs_bilinear_coefficients(
    dc: np.ndarray, nu: np.ndarray, dt: float = DT
) -> tuple[np.ndarray, np.ndarray]:
    h_step = 0.5 * dt * nu
    b = (1.0 - h_step) / (1.0 + h_step)
    a = (dc - 1.0) * 2.0 * h_step / (1.0 + h_step)
    return b, a


class GeneralPureMass:
    """Exact O(L) tridiagonal LDL^T normal-electric solver for arbitrary layer count L."""

    def __init__(self, links: np.ndarray, width: int, sigma: float = SIGMA_DEFAULT, dt: float = DT):
        L_cur = len(links)
        self.layers = L_cur
        nodes = np.eye(L_cur + 1)[:, 1:-1]
        self.A = (nodes[:-1] + nodes[1:]) * 0.5
        self.D = np.diff(nodes, axis=0)
        strength, alpha = layer_parameters(links, sigma)
        d1, t1, a1 = bilinear_pole(alpha, dt)
        dd, td, ad = bilinear_pole(alpha + strength, dt)
        self.t1 = t1[:, None]
        self.a1 = (strength * a1)[:, None]
        self.td = td[:, None]
        self.ad = (-0.25 * strength * ad)[:, None]

        direct = np.eye(L_cur - 1) + self.A.T @ ((strength * d1)[:, None] * self.A)
        direct -= 0.25 * self.D.T @ ((strength * dd)[:, None] * self.D)
        self.direct = direct
        self.inv = np.linalg.inv(direct)

        # Precompute exact LDL^T tridiagonal factors of `direct` (size m = L_cur - 1).
        m = L_cur - 1
        diag = np.diag(direct).copy()
        sub = np.diag(direct, -1).copy()
        ell = np.zeros(m - 1)
        piv = np.zeros(m)
        piv[0] = diag[0]
        for k in range(m - 1):
            ell[k] = sub[k] / piv[k]
            piv[k + 1] = diag[k + 1] - ell[k] * sub[k]
        self.ldlt_ell = ell
        self.ldlt_inv_piv = 1.0 / piv

        self.ha = np.zeros((L_cur, width))
        self.hd = np.zeros_like(self.ha)

    def reset(self) -> None:
        self.ha.fill(0.0)
        self.hd.fill(0.0)

    def solve_tridiag(self, rhs: np.ndarray) -> np.ndarray:
        """In-place-friendly O(L) forward/backward sweep on (L-1, width)."""
        out = rhs.copy()
        ell = self.ldlt_ell
        inv_piv = self.ldlt_inv_piv
        m = out.shape[0]
        for k in range(m - 1):
            if ell[k] != 0.0:
                out[k + 1] -= ell[k] * out[k]
        out *= inv_piv[:, None]
        for k in range(m - 2, -1, -1):
            if ell[k] != 0.0:
                out[k] -= ell[k] * out[k + 1]
        return out

    def apply(self, raw: np.ndarray) -> np.ndarray:
        # Sparse O(L) stencil assembly of rhs = raw - A^T ha - D^T hd:
        rhs = raw - 0.5 * (self.ha[:-1] + self.ha[1:]) - (self.hd[:-1] - self.hd[1:])
        value = self.solve_tridiag(rhs)
        # Update edge registers in O(L):
        avg = np.empty_like(self.ha)
        avg[0] = 0.5 * value[0]
        avg[1:-1] = 0.5 * (value[:-1] + value[1:])
        avg[-1] = 0.5 * value[-1]

        diff = np.empty_like(self.hd)
        diff[0] = value[0]
        diff[1:-1] = value[1:] - value[:-1]
        diff[-1] = -value[-1]

        self.ha *= self.t1
        self.ha += self.a1 * avg
        self.hd *= self.td
        self.hd += self.ad * diff
        return value


class GeneralPecLayer(FluxLift):
    """Six-face matched Yee open-boundary box with arbitrary layer thickness L."""

    def __init__(self, shape=SHAPE, dt: float = DT, layers: int = 6, sigma: float = SIGMA_DEFAULT):
        self.links, self.dual = links_for_layers(layers)
        self.sigma = float(sigma)
        super().__init__(shape, dt, layers=layers, kind="wall", fit_b=False)

        lengths_table = np.ones(2 * layers + 1)
        lengths_table[1::2] = self.links
        lengths_table[2 : 2 * layers : 2] = self.dual
        lengths_table[-1] = lengths_table[-2]
        depths_grid = np.arange(len(lengths_table)) / (2 * layers)

        def dc(u):
            return 1.0 / np.interp(u, depths_grid, lengths_table)

        def rate(u):
            s_val, a_val = layer_parameters(1.0 / dc(u), self.sigma)
            return s_val + a_val

        for (forward, _, axis), derivative in self._memory.items():
            for section, _, b, a, _ in derivative.strips:
                sl = section[axis]
                pos = np.arange(sl.start, sl.stop) - layers + (0.5 if forward else 0.0)
                depth = np.maximum.reduce((np.zeros_like(pos), -pos, pos - shape[axis])) / layers
                before, drive = cfs_bilinear_coefficients(dc(depth), rate(depth), dt)
                b[:] = before.reshape(b.shape)
                a[:] = 0.5 * drive.reshape(a.shape)

        self.solves = {}
        for forward, i, d in self._memory:
            if not forward:
                n = self._grid.shape[d]
                width = np.prod(self._grid.shape) // n
                self.solves[i, d] = [
                    (s, GeneralPureMass(self.links, width, self.sigma, dt))
                    for s in (slice(layers - 1, 0, -1), slice(n - layers + 1, n))
                ]

    def initialize(self, sample) -> None:
        super().initialize(sample)
        for pair in self.solves.values():
            for _, solver in pair:
                solver.reset()

    def _modify(self, forward: bool, i: int, d: int, diff: np.ndarray) -> None:
        if forward:
            key = (forward, i, d)
            for (sl, memory, b, a, _), frozen in zip(self._memory[key].strips, self.original[key]):
                raw = diff[sl]
                change = raw - frozen
                raw += memory
                memory *= b
                memory += a * change
                raw += memory
            return
        lines = np.moveaxis(diff, d, 0)
        for section, solver in self.solves[i, d]:
            raw = lines[section]
            raw[:] = solver.apply(raw.reshape(self.layers - 1, -1)).reshape(raw.shape)

    def active_memory_bytes(self) -> dict[str, int]:
        field_bytes = int(self._grid.e.nbytes + self._grid.b.nbytes)
        faraday_bytes = int(
            sum(
                mem.nbytes + orig.nbytes
                for (forward, i, d), der in self._memory.items()
                if forward
                for (_, mem, *_), orig in zip(der.strips, self.original[forward, i, d])
            )
        )
        ampere_bytes = int(
            sum(
                solver.ha.nbytes + solver.hd.nbytes
                for pair in self.solves.values()
                for _, solver in pair
            )
        )
        return {
            "grid_eb_bytes": field_bytes,
            "faraday_aux_and_frozen_bytes": faraday_bytes,
            "ampere_aux_bytes": ampere_bytes,
            "total_active_bytes": field_bytes + faraday_bytes + ampere_bytes,
        }


def clone_general_pec(initial: GeneralPecLayer) -> GeneralPecLayer:
    old = initial._grid
    grid = _Block(old.lo, old.hi, old.e.dtype)
    np.copyto(grid.e, old.e)
    np.copyto(grid.b, old.b)
    memo = {
        id(old): grid,
        id(initial.E): grid.E[initial._physical],
        id(initial.B): grid.B[initial._physical],
    }
    faces = []
    for axis in range(3):
        section = [slice(None)] * 3
        section[axis] = 0
        for comp in range(3):
            if comp != axis:
                faces.append(grid.E[(comp, *section)])
    for (old_face, _), new_face in zip(initial.wall, faces, strict=True):
        memo[id(old_face)] = new_face
    return copy.deepcopy(initial, memo)


@lru_cache(maxsize=None)
def _gauss_rule(order: int):
    return leggauss(order)


def quad_sections(cuts, order: int) -> tuple[np.ndarray, np.ndarray]:
    g, w = _gauss_rule(order)
    angle = np.pi * (g + 1.0) / 2.0
    frac = (1.0 - np.cos(angle)) / 2.0
    weights = w * np.pi * np.sin(angle) / 4.0
    pts, measure = [], []
    for low, high in zip(cuts[:-1], cuts[1:]):
        pts.extend(low + (high - low) * frac)
        measure.extend(weights * (high - low) / np.pi)
    return np.array(pts), np.array(measure)


@lru_cache(maxsize=4)
def cached_lattice_green(extent: int, order: int = 144) -> np.ndarray:
    return lattice_green(extent, order)


def _kx_nodes_general(
    ell: int, m_shift: int, n_period: int, order: int
) -> tuple[np.ndarray, np.ndarray]:
    def offset_fn(k):
        theta = (m_shift * k + 2.0 * np.pi * ell) / n_period
        return 4.0 * np.sin(k / 2.0) ** 2 - 16.0 * np.sin(theta / 2.0) ** 2

    probe = np.linspace(0.0, np.pi, 257)
    cuts = [0.0, np.pi]
    for level in (0.0, -4.0, -8.0):
        dist = offset_fn(probe) - level
        for idx in np.flatnonzero(dist[:-1] * dist[1:] < 0.0):
            cuts.append(
                brentq(lambda v: offset_fn(v) - level, probe[idx], probe[idx + 1], xtol=2.0e-15)
            )
    if m_shift != 0:
        for n_mult in range(-2, abs(m_shift) + 3):
            k_zero = (n_period * n_mult * np.pi - 2.0 * np.pi * ell) / m_shift
            if 0.0 < k_zero < np.pi:
                cuts.append(k_zero)
    cuts = [0.0, *sorted(v for v in set(cuts) if 1.0e-12 < v < np.pi - 1.0e-12), np.pi]
    return quad_sections(cuts, order)


def _coefficients_for_links(
    theta: float, links: np.ndarray, sigma: float = SIGMA_DEFAULT, dt: float = DT
):
    drive = np.where(links == 1.0, 0.0, sigma)
    alpha = np.divide(drive, links - 1.0, out=np.ones_like(drive), where=drive != 0.0)
    da = dt / (2.0 + dt * alpha)
    dd = dt / (2.0 + dt * (alpha + drive))
    ta, td = 1.0 - 2.0 * da * alpha, 1.0 - 2.0 * dd * (alpha + drive)
    increment = np.expm1(-1j * theta)
    stretch = 1.0 + drive / (alpha - 2j * np.tan(theta / 2.0) / dt)
    return (
        stretch,
        -drive * dd / (increment + 1.0 - td),
        drive * da * (1.0 + ta) / (increment + 1.0 - ta),
        -0.25 * drive * dd * (1.0 + td) / (increment + 1.0 - td),
    )


def _outward(r: np.ndarray, stretch: np.ndarray):
    a = ((stretch - 1.0) / (stretch + 1.0))[:, None]
    divisor = 1.0 - a * r
    nodes = np.vstack((np.ones(r.shape), np.cumprod((r - a) / divisor, axis=0)))
    edges = nodes[:-1] * (1.0 - a) / divisor
    return nodes.T, edges.T


def _plane(ks: np.ndarray, size: int, L_cur: int, stretch: np.ndarray):
    ks = np.atleast_1d(ks)
    n = np.exp(1j * ks[:, None] * np.arange(-L_cur, size + L_cur + 1))
    h = n.copy()
    r = np.exp(1j * ks)
    low, edge_low = _outward(r.conj(), stretch)
    high, edge_high = _outward(r, stretch)
    upper = np.exp(1j * ks * size)[:, None]
    n[:, :L_cur] = low[:, L_cur:0:-1]
    h[:, :L_cur] = edge_low[:, ::-1] * r.conj()[:, None]
    n[:, L_cur + size :] = high * upper
    h[:, L_cur + size : L_cur + size + L_cur] = edge_high * upper
    return n, h


def _native_strip(a: np.ndarray, axis: int, side: int, shape, L_cur: int, nodes: bool = False):
    transverse_crop = [slice(None, -1)] * 3
    transverse_crop[axis] = slice(None)
    depth_first = np.moveaxis(a[tuple(transverse_crop)], axis, 0)
    if nodes:
        return depth_first[L_cur::-1] if side == 0 else depth_first[L_cur + shape[axis] :]
    return depth_first[:L_cur] if side == 0 else depth_first[L_cur + shape[axis] :]


def install_general(
    arrays: dict[str, np.ndarray], frame: np.ndarray, layers: int, shape=SHAPE
) -> tuple[GeneralPecLayer, dict]:
    """Install a precomputed open-material state of thickness `layers` into GeneralPecLayer."""
    box = GeneralPecLayer(shape=shape, dt=DT, layers=layers)
    box.known_layer_initial = False
    halos = (np.asarray(frame.shape[1:]) - box.shape) // 2
    halo = int(halos[0])
    read = snapshot(frame, halo)
    box.initialize(read)
    g = box._grid
    for name, dest in (("E", g.E), ("B", g.B)):
        dest[:] = arrays[name]
    box._pec()

    for (forward, i, d), derivative in box._memory.items():
        if forward:
            for side, (_, mem, *_) in enumerate(derivative.strips):
                np.moveaxis(mem, d, 0)[:] = arrays[f"far_{i}_{d}_{side}"]
    for (i, d), pair in box.solves.items():
        transverse = tuple(length for axis, length in enumerate(g.shape) if axis != d)
        for side, (_, mass) in enumerate(pair):
            for tag in ("ha", "hd"):
                getattr(mass, tag).reshape(layers, *transverse)[:] = arrays[f"{tag}_{i}_{d}_{side}"]

    restore_physical(box, frame, halo)

    # Close normal traces for exact discrete Gauss and div B = 0:
    core = region(box.shape, halo, 0)[1:]
    inner = box._physical[1:]
    defect = divergence(box, False)
    multiplicity = np.zeros(box.shape, int)
    for d in range(3):
        high = [slice(None)] * 3
        high[d] = -1
        multiplicity[tuple(high)] += 1
    for d in range(3):
        low, sample, high, face = list(inner), list(core), list(inner), [slice(None)] * 3
        low[d], sample[d] = box.layers - 1, halo - 1
        high[d], face[d] = box.layers + box.shape[d], -1
        box._grid.E[(d, *low)] = frame[(d, *sample)]
        box._grid.B[(d, *high)] -= defect[tuple(face)] / multiplicity[tuple(face)]

    target = np.zeros(box.shape)
    for d in range(3):
        neighbor = list(core)
        neighbor[d] = slice(halo - 1, halo + box.shape[d] - 1)
        target += frame[(d, *core)] - frame[(d, *neighbor)]
    div_e = divergence(box, True)
    gauss_res = [
        float(abs(div_e - target).max()),
        float(abs(divergence(box, False)).max()),
        float(abs(div_e.sum() - target.sum())),
    ]
    return box, {
        "layers": layers,
        "links": box.links.tolist(),
        "inferred_initial_net_charge": float(target.sum()),
        "gauss_divB_flux_after_closure": gauss_res,
        "memory_bytes": box.active_memory_bytes(),
    }
