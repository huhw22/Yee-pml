"""Shared Yee loop and measurement protocol for Fig. 4b."""

import os
import sys
from pathlib import Path
from time import perf_counter_ns

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cpml import PmlBox
from yee_boundary import MatchedYee
from yee_boundary.layer import NormalChain

SHAPE, DT = (20, 16, 16), 0.5
LAYERS = (4, 6, 8, 10, 12, 14)
WARMUP = 12
SEED = 20261204


def assemble_rhs(raw, hp, hm):
    """Subtract A^T h_+ and D^T h_- in outward order. Link 1 has no memory."""
    raw[0] = raw[0] - 0.5 * hp[0] + hm[0]
    raw[1:] -= 0.5 * (hp[:-1] + hp[1:])
    raw[1:] -= hm[:-1] - hm[1:]


class MatchedDerivative:
    """Two strips of L-1 active links, in outward order, no reference buffers."""

    def __init__(self, shape, axis, forward, chain):
        self.axis, self.forward, self.chain = axis, forward, chain
        n = chain.layers - 1
        cross = tuple(size for i, size in enumerate(shape) if i != axis)
        self.state = np.zeros((2, 1 if forward else 2, n, *cross))
        self.low = slice(0, n) if forward else slice(1, n + 1)
        self.high = slice(-n, None)
        b, a = chain.be, chain.ce
        self.b = b[:, None, None]
        self.g = ((1 + b) * a)[:, None, None]
        self.direct = (1 + a)[:, None, None]
        self.bp = chain.bp[:, None, None]
        self.gp = ((1 + chain.bp) * chain.cp / 2)[:, None, None]
        self.gm = self.g / 4

    def reset(self):
        self.state.fill(0)

    def apply(self, diff):
        lines = np.moveaxis(diff, self.axis, 0)
        for raw, mem in zip((lines[self.low][::-1], lines[self.high]), self.state):
            if self.forward:
                (he,) = mem
                value = self.direct * raw + he
                he[:] = self.b * he + self.g * raw
                raw[:] = value
            else:
                hp, hm = mem
                assemble_rhs(raw, hp, hm)
                for j, factor in enumerate(self.chain.lower):
                    raw[j + 1] -= factor * raw[j]
                raw *= self.chain.inv_diag[:, None, None]
                for j in reversed(range(len(self.chain.lower))):
                    raw[j] -= self.chain.lower[j] * raw[j + 1]
                right = np.empty_like(raw)
                right[:-1], right[-1] = raw[1:], 0
                hp[:] = self.bp * hp + self.gp * (raw + right)
                hm[:] = self.b * hm + self.gm * (right - raw)


def build(layers, matched):
    box = PmlBox(SHAPE, DT, layers=layers)
    if matched:
        chain = NormalChain(layers, DT)
        box._memory = {
            (f, i, d): MatchedDerivative(box._grid.shape, d, f, chain) for f, i, d in box._memory
        }
    box.initialize(lambda *args: 0.0)
    return box


def memory(box, matched):
    g = box._grid
    fields = g.e.nbytes + g.b.nbytes
    if matched:
        aux = sum(der.state.nbytes for der in box._memory.values())
    else:
        aux = sum(mem.nbytes for der in box._memory.values() for _, mem, *_ in der.strips)
    nx, ny, nz = g.shape
    sites = ny * nz + nz * nx + nx * ny
    assert aux == 8 * sites * (12 * (box.layers - 1) if matched else 8 * box.layers)
    return {
        "grid_eb_bytes": fields,
        "dynamic_history_bytes": aux,
        "total_active_bytes": fields + aux,
        "shared_curl_workspace_bytes": g.scratch_j.nbytes + g.scratch_k.nbytes,
    }


def check(layers, current):
    """A separate nonzero trajectory checks indexing, both half-steps and outer faces."""
    test = build(layers, True)
    base = MatchedYee(SHAPE, layers=layers, dt=DT)
    gap = 0.0
    sel = (slice(None), slice(None, -1), slice(None, -1), slice(None, -1))
    for _ in range(32):
        test.step(current)
        base.step(current)
        for u, v in (
            (test._grid.E, base.E_full[sel]),
            (test._grid.B, base.B_full[sel]),
        ):
            gap = max(gap, float(np.max(np.abs(u - v))))
            np.testing.assert_allclose(u, v, rtol=0, atol=1.0e-13)
    return gap


def benchmark(layers, blocks, length, prepare=None):
    j = np.random.default_rng(SEED + layers).uniform(-1.0e-4, 1.0e-4, (3, *SHAPE))
    gap = check(layers, j)
    boxes = [build(layers, True), build(layers, False)]
    sizes = [memory(box, idx == 0) for idx, box in enumerate(boxes)]
    if prepare is not None:
        prepare(boxes, layers)
    times = np.empty((2, blocks, length), dtype=np.int64)
    for box in boxes:
        for _ in range(WARMUP):
            box.step(j)
    for group in range(blocks):
        # AB then BA for successive pairs. Keep the same number of steps per box.
        for idx in (0, 1) if group % 2 == 0 else (1, 0):
            step = boxes[idx].step
            dest = times[idx, group]
            for k in range(length):
                start = perf_counter_ns()
                step(j)
                dest[k] = perf_counter_ns() - start
    for box in boxes:
        assert np.isfinite(box._grid.e).all() and np.isfinite(box._grid.b).all()
    p = {}
    for idx, name in enumerate(("matched", "cpml")):
        low, med, high = np.percentile(times[idx], [25, 50, 75]) / 1.0e6
        p[name + "_step_median_ms"] = float(med)
        p[name + "_step_p25_p75_ms"] = [float(low), float(high)]
        p[name + "_memory_bytes"] = sizes[idx]
    p["cpml_total_active_bytes"] = sizes[1]["total_active_bytes"]
    p["matched_over_cpml_time_ratio"] = p["matched_step_median_ms"] / p["cpml_step_median_ms"]
    p["matched_over_cpml_total_memory_ratio"] = (
        sizes[0]["total_active_bytes"] / sizes[1]["total_active_bytes"]
    )
    print(
        f"L={layers:2}  {p['matched_step_median_ms']:.4f} / {p['cpml_step_median_ms']:.4f} ms  "
        f"ratios {p['matched_over_cpml_time_ratio']:.3f}, {p['matched_over_cpml_total_memory_ratio']:.3f}  "
        f"gap={gap:.2e}",
        flush=True,
    )
    return {
        "L": layers,
        "performance": p,
        "max_field_gap_32_steps": gap,
        "matched_ns": times[0].tolist(),
        "cpml_ns": times[1].tolist(),
    }
