"""Arithmetic counts and compiled strip kernels for the timing comparison."""

from collections import Counter
from typing import ClassVar

import run_recurrence_timing as ref

# isort: split
# Import the benchmark first so it sets the thread limits before NumPy loads.
import numpy as np

L = 12


def make_current():
    return np.random.default_rng(ref.SEED + L).uniform(-1.0e-4, 1.0e-4, (3, *ref.SHAPE))


def operations(layers=L):
    x, y, z = (n + 2 * layers for n in ref.SHAPE)
    m = layers - 1
    columns = 4 * (x * y + y * z + z * x)  # two faces and two polarizations per axis
    base = 30 * x * y * z + 6 * int(np.prod(ref.SHAPE))
    per = {
        "Faraday": 5 * m,
        "rhs": 3 + 5 * (m - 1),  # one history pair at the first node
        "sweeps": 4 * (m - 1) + m,
        "hp_hm": 8 * m,
    }
    matched = columns * sum(per.values())
    cpml = columns * (10 * layers)
    return {
        "shared": base,
        "matched_per_column": per,
        "columns": columns,
        "CPML": base + cpml,
        "matched": base + matched,
        "ratio": (base + matched) / (base + cpml),
        "planar_formula": (30 * layers + 46 * m) / (50 * layers),
        "planar_with_endpoints": (30 * layers + 2 * sum(per.values())) / (50 * layers),
    }


class CountedArray(np.ndarray):
    """Count scalar results of the NumPy array operations in one untimed step."""

    counts: ClassVar[Counter] = Counter()

    def __array_ufunc__(self, fun, mode, *args, **kw):
        if "out" in kw:
            kw["out"] = tuple(np.asarray(a) for a in kw["out"])
        arr = getattr(fun, mode)(*(np.asarray(a) for a in args), **kw)
        self.counts[fun.__name__] += arr.size
        return arr.view(CountedArray)


def instrument(obj):
    if isinstance(obj, np.ndarray):
        return obj.view(CountedArray)
    if isinstance(obj, tuple):
        return tuple(instrument(i) for i in obj)
    if isinstance(obj, list):
        return [instrument(i) for i in obj]
    if isinstance(obj, dict):
        return {key: instrument(v) for key, v in obj.items()}
    if hasattr(obj, "__dict__"):
        for key, val in vars(obj).items():
            setattr(obj, key, instrument(val))
    return obj


def check_ops(layers=L):
    result = {}
    for matched, name in ((False, "CPML"), (True, "matched")):
        box = instrument(ref.build(layers, matched))
        CountedArray.counts.clear()
        box.step(make_current().view(CountedArray))
        result[name] = dict(CountedArray.counts)
        assert sum(CountedArray.counts.values()) == operations(layers)[name]
    return result


def compile_kernels(numba):
    # No parallel=True, no fastmath, no JIT during timed calls. a,b,c refer
    # to the contiguous three-dimensional view (before, normal, after).
    global cpml_strip, faraday_strip, ampere_strip

    @numba.njit
    def cpml_strip(raw, start, mem, b, a, inv):
        for u in range(raw.shape[0]):
            for j in range(mem.shape[1]):
                for v in range(raw.shape[2]):
                    value = raw[u, start + j, v]
                    mem[u, j, v] = b[j] * mem[u, j, v] + a[j] * value
                    raw[u, start + j, v] = inv[j] * value + mem[u, j, v]

    from yee_boundary._compiled import ampere_strip as ampere
    from yee_boundary._compiled import faraday_strip as faraday

    ampere_strip, faraday_strip = ampere, faraday


class Compiled:
    """Same Yee loop and buffers, with compiled loops for both sets of filters."""

    def __init__(self, der, axis, forward, layers=L):
        shape = tuple(n + 2 * layers for n in ref.SHAPE)
        before = int(np.prod(shape[:axis]))
        after = int(np.prod(shape[axis + 1 :]))
        self.shape = (before, shape[axis], after)
        self.calls = []
        if hasattr(der, "strips"):
            self.fn = cpml_strip
            for section, mem, b, a, inv in der.strips:
                self.calls.append(
                    (
                        section[axis].start,
                        mem.reshape(before, layers, after),
                        b.ravel(),
                        a.ravel(),
                        inv.ravel(),
                    )
                )
        else:
            self.fn = faraday_strip if forward else ampere_strip
            for side, mem in enumerate(der.state):
                start = (der.high.start + shape[axis]) if side else der.low.stop - 1
                step = 1 if side else -1
                hist = mem.reshape(mem.shape[0], layers - 1, before, after)
                if forward:
                    coeff = (der.direct, der.b, der.g)
                else:
                    coeff = (
                        der.chain.lower,
                        der.chain.inv_diag,
                        der.bp,
                        der.gp,
                        der.b,
                        der.gm,
                    )
                self.calls.append((start, step, *hist, *(a.ravel() for a in coeff)))

    def apply(self, diff):
        view = diff.reshape(self.shape)
        for args in self.calls:
            self.fn(view, *args)
