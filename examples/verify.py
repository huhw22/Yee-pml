"""Recompute selected benchmarks, then compare with archived scalar diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import pulse

EXPECTED = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))


def check_peak(values, record):
    # Absolute tolerance for quadrature and summation differences across platforms.
    np.testing.assert_allclose(np.max(values, axis=0), record["peak"], rtol=1e-6, atol=2e-12)
    np.testing.assert_array_equal(np.argmax(values, axis=0), record["step"])


def check_pair(curves, case):
    for region in ("wall", "core", "full"):
        check_peak(curves[region], EXPECTED[case][region])
    # These early samples are particularly sensitive to a mismatched history.
    if curves["wall"][1, 0] > 2e-11:
        raise AssertionError("large first-step error in straight-prehistory loading")
    np.testing.assert_allclose(
        curves["wall"][5, 0], EXPECTED[case]["wall_entry_step5"], rtol=0, atol=2e-12
    )


def run(case, backend="numpy"):
    if case == "static":
        from . import static

        if not static.run(backend=backend) < 1e-12:
            raise AssertionError("static field drifted")
    elif case == "pulse":
        values = pulse.run(reference=True, backend=backend)
        for i, region in enumerate(("wall", "core", "full")):
            check_peak(values[:, i], EXPECTED["pulse"][region])
    elif case == "relaxation":
        from . import relaxation

        curve = relaxation.run(backend=backend)
        np.testing.assert_allclose(curve[-1], EXPECTED[case], rtol=1e-6, atol=2e-12)
    else:
        from . import pair

        check_pair(pair.run(long=case == "long", reference=True, backend=backend), case)
    print(f"PASS  {case}", flush=True)


if __name__ == "__main__":
    cases = ("static", "pulse", "relaxation", "short", "long")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "numba"), default="numpy")
    parser.add_argument("case", choices=(*cases, "all"))
    arg = parser.parse_args()
    for case in cases if arg.case == "all" else (arg.case,):
        run(case, backend=arg.backend)
