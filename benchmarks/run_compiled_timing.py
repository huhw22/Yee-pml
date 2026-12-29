"""Field-update timing. Both sets of boundary kernels are compiled, the Yee loop is shared."""

import argparse
import json
import os
import platform
from pathlib import Path

import diagnose_recurrence as diag
import run_recurrence_timing as ref

# isort: split
# The original timing module sets the thread limits before importing NumPy.
import numba
import numpy as np

HERE = Path(__file__).resolve().parent


def prepare(boxes, layers):
    for box in boxes:
        for key, der in box._memory.items():
            forward, _, axis = key
            box._memory[key] = diag.Compiled(der, axis, forward, layers)


def check(layers):
    """Compile first. Check every field sample at each step, then all memories."""
    current = np.random.default_rng(ref.SEED + layers).uniform(-1e-4, 1e-4, (3, *ref.SHAPE))
    errors = {}
    for matched in (True, False):
        box = ref.build(layers, matched)
        original = box._memory.copy()
        prepare([box], layers)
        plain = ref.build(layers, matched)
        gap = 0.0
        for n in range(40):
            src = current * (1 + (n % 5) * 0.02)
            box.step(src)
            plain.step(src)
            for u, v in ((box._grid.e, plain._grid.e), (box._grid.b, plain._grid.b)):
                np.testing.assert_allclose(u, v, rtol=0, atol=1e-13)
                gap = max(gap, float(np.max(abs(u - v))))
        for key, der in original.items():
            target = plain._memory[key]
            if matched:
                pairs = [(der.state, target.state)]
            else:
                pairs = [(a[1], b[1]) for a, b in zip(der.strips, target.strips, strict=True)]
            for u, v in pairs:
                np.testing.assert_allclose(u, v, rtol=0, atol=1e-13)
                gap = max(gap, float(np.max(abs(u - v))))
        errors["matched" if matched else "cpml"] = gap
    return errors


def count(layers):
    ops = diag.operations(layers)
    return {"matched": ops["matched"], "cpml": ops["CPML"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=5)
    parser.add_argument("--output", type=Path, default=HERE / "benchmark_compiled_recurrence.json")
    args = parser.parse_args()
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        )
    diag.compile_kernels(numba)
    errors = {L: check(L) for L in ref.LAYERS}
    counts = {L: diag.check_ops(L) for L in ref.LAYERS}
    print("Field and memory checks", errors, flush=True)
    result = {
        "cpu_model": cpu,
        "pinned_cpu": args.cpu if hasattr(os, "sched_setaffinity") else None,
        "threads": 1,
        "dtype": "float64",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "shape": ref.SHAPE,
        "dt": ref.DT,
        "seed_plus_L": ref.SEED,
        "warmup": ref.WARMUP,
        "blocks": 12,
        "steps_per_block": 40,
        "order": "AB BA, repeated",
        "timed": "Same complete PmlBox.step including both compiled strip filters, current and PEC",
        "excluded": "allocation, loading, JIT, precomputation, checks, warmup, deposition, reporting",
        "clock": "perf_counter_ns",
        "storage": "fields with halos plus dynamic histories",
        "records": [],
    }
    for L in ref.LAYERS:
        rec = ref.benchmark(L, 12, 40, prepare)
        rec["max_gap_compiled_40_steps"] = errors[L]
        rec["operation_counts"] = count(L)
        rec["array_op_counts"] = counts[L]
        result["records"].append(rec)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
