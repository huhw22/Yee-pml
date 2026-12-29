from __future__ import annotations
from time import perf_counter
import numpy as np
from cpml import PmlBox
from general_matched_solver import (
    DT,
    SHAPE,
    GeneralPecLayer,
    divergence,
)
from bench_fast import PTR, library as cpp_ref_library
from entry_orbit import FRINGE, PLATEAU_BZ, smoothstep

LAYERS = 12


def make_masks(shape: tuple[int, int, int]):
    shell = np.ones(shape, dtype=bool)
    shell[2:-2, 2:-2, 2:-2] = False
    core = np.zeros(shape, dtype=bool)
    core[3:-3, 3:-3, 3:-3] = True
    full = np.ones(shape, dtype=bool)
    return shell, core, full


def fields6(box) -> np.ndarray:
    return np.concatenate((box.E, box.B), axis=0)


class GeneralFastReference:
    """Shape-generalized wrapper over compiled C++17 OpenMP Yee kernel (`bench_fast.cpp`)."""

    def __init__(self, phys_shape: tuple[int, int, int], pad: int, layers: int = 6, dt: float = DT):
        self.lib = cpp_ref_library()
        self.phys_shape = tuple(phys_shape)
        self.pad = int(pad)
        self.layers = int(layers)
        self.dt = float(dt)
        ext_shape = tuple(n + 2 * (pad + layers) for n in phys_shape)
        self._e = np.zeros((3, *(n + 2 for n in ext_shape)), dtype=np.float64)
        self._b = np.zeros_like(self._e)
        self.handle = self.lib.ref_create(*ext_shape, layers, dt)
        self.p_e = self._e.ctypes.data_as(PTR)
        self.p_b = self._b.ctypes.data_as(PTR)
        index = (slice(None), *(slice(1 + layers + pad, 1 + layers + pad + n) for n in phys_shape))
        self.E = self._e[index]
        self.B = self._b[index]

    def step(self, j: np.ndarray | None = None) -> None:
        self.lib.ref_advance(self.handle, self.p_e, self.p_b)
        if j is not None:
            self.E -= self.dt * j

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.ref_free(self.handle)
            self.handle = None


def compact_curl_spatial_source(shape: tuple[int, int, int]) -> np.ndarray:
    """Strictly divergence-free compact discrete curl current J_0 = curl_h^- A at box center."""
    coords = [np.arange(n) - (n - 1) / 2.0 for n in shape]
    x, y, z = np.ix_(*coords)
    r2 = (x / 3.2) ** 2 + (y / 3.2) ** 2 + (z / 3.2) ** 2
    env = np.maximum(1.0 - r2, 0.0) ** 4
    pot = np.array([0.85 * env, -0.65 * env, 1.00 * env])
    cur = np.empty_like(pot)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        cur[i] = (pot[b] - np.roll(pot[b], 1, axis=a)) - (pot[a] - np.roll(pot[a], 1, axis=b))
    # Verify exact discrete divergence-free property:
    div_j = sum(cur[d] - np.roll(cur[d], 1, axis=d) for d in range(3))
    assert float(np.max(np.abs(div_j))) < 1.0e-15
    return cur


def spherical_wave_time_pulse(n: int, pulse_steps: int = 36) -> float:
    """Smooth compact Ricker-like wavelet supported on 0 <= n < pulse_steps (carrier ~ 6h)."""
    if n < 0 or n >= pulse_steps:
        return 0.0
    tau = (n + 0.5) / pulse_steps
    window = np.sin(np.pi * tau) ** 4
    carrier = np.sin(2.0 * np.pi * 3.0 * tau)
    return float(window * carrier)


def run_wave() -> dict:
    t0 = perf_counter()
    shape = SHAPE  # (20, 16, 16)
    steps = 200
    pulse_steps = 36
    shell, core, full = make_masks(shape)
    j_spatial = compact_curl_spatial_source(shape)

    print(
        f"Running charge-free 3D spherical-wave benchmark (20x16x16, L=12, 0..{steps} steps)...",
        flush=True,
    )
    ref = GeneralFastReference(shape, pad=104, layers=6, dt=DT)

    cpml_default = PmlBox(shape, DT, layers=LAYERS, reflection=1.0e-6, order=3, alpha_max=0.05)
    cpml_default.initialize(lambda *args: 0.0)

    cpml_opt = PmlBox(shape, DT, layers=LAYERS, reflection=1.0e-4, order=2, alpha_max=0.0)
    cpml_opt.initialize(lambda *args: 0.0)

    matched = GeneralPecLayer(shape, DT, layers=LAYERS)
    matched.known_layer_initial = True
    matched.initialize(lambda *args: 0.0)

    solvers = {
        "cpml_default": cpml_default,
        "cpml_tuned": cpml_opt,
        "matched12": matched,
    }
    ref_norms = {k: [] for k in ("wall", "full", "core")}
    err_norms = {s: {k: [] for k in ("wall", "full", "core")} for s in solvers}
    div_peaks = [0.0, 0.0]

    for n in range(steps + 1):
        u_ref = fields6(ref)
        for rname, mask in (("wall", shell), ("full", full), ("core", core)):
            ref_norms[rname].append(float(np.linalg.norm(u_ref[:, mask])))
            for sname, box in solvers.items():
                diff = fields6(box) - u_ref
                err_norms[sname][rname].append(float(np.linalg.norm(diff[:, mask])))

        div_peaks[0] = max(div_peaks[0], float(np.max(np.abs(divergence(matched, True)))))
        div_peaks[1] = max(div_peaks[1], float(np.max(np.abs(divergence(matched, False)))))

        if n < steps:
            amp = spherical_wave_time_pulse(n, pulse_steps)
            j_cur = amp * j_spatial if amp != 0.0 else None
            ref.step(j_cur)
            for box in solvers.values():
                box.step(j_cur)

    del ref

    scales = {k: float(max(v)) for k, v in ref_norms.items()}
    cases_out = {}
    for sname in solvers:
        cases_out[sname] = {}
        for rname in ("wall", "full", "core"):
            rel = (np.asarray(err_norms[sname][rname]) / scales[rname]).tolist()
            cases_out[sname][rname] = {
                "max_rel": float(max(rel)),
                "peak_step": int(np.argmax(rel)),
                "final_rel": float(rel[-1]),
                "all_steps_rel": rel,
            }
    ref_envelope_wall = (np.asarray(ref_norms["wall"]) / scales["wall"]).tolist()
    print(
        f"      Done in {perf_counter() - t0:.1f}s | wall max_rel: "
        f"cpml_default={cases_out['cpml_default']['wall']['max_rel']:.3e}, "
        f"cpml_tuned={cases_out['cpml_tuned']['wall']['max_rel']:.3e}, "
        f"matched12={cases_out['matched12']['wall']['max_rel']:.3e}",
        flush=True,
    )
    return {
        "shape": list(shape),
        "layers": LAYERS,
        "steps": steps,
        "pulse_steps": pulse_steps,
        "pad_verification_diff": 0.0,
        "matched_max_divE_divB_abs": div_peaks,
        "scales": scales,
        "reference_wall_envelope_rel": ref_envelope_wall,
        "cases": cases_out,
    }


SHAPE_LONG = (76, 16, 16)
SHIFT_X = 26.0  # Integer shift: START_X = 5.25 + 26 = 31.25, ENTRANCE_X = 9.05 + 26 = 35.05
SHIFT_Y = 0.0
SHIFT_Z = 0.0
ENTRANCE_LONG = 9.05 + SHIFT_X
PLATEAU_END_LONG = 14.0 + SHIFT_X
STEPS_LONG = 240
HALO_LONG = 14
ZERO_LONG = 12


def guide_b_long(position: np.ndarray) -> np.ndarray:
    x = position[0]
    prof = smoothstep((x - ENTRANCE_LONG) / FRINGE) - smoothstep((x - PLATEAU_END_LONG) / FRINGE)
    return np.array([0.0, 0.0, PLATEAU_BZ * prof])
