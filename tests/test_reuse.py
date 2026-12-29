"""Check the public entry points without depending on the internal state layout."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from examples.one_line import trace
from examples.your_solver import advance, current_loop
from yee_boundary import MatchedLayer, MatchedYee, NormalChain

ROOT = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def test_caller_owned_fields(self):
        rng = np.random.default_rng(913)
        for width in (2, 6, 12):
            with self.subTest(width=width):
                shape = (9, 8, 7)
                layer = MatchedLayer(shape, layers=width, dt=0.37)
                box = MatchedYee(shape, layers=width, dt=layer.dt)
                e, b = rng.normal(size=(2, *layer.field_shape))
                layer.restore_pec(e)
                box.E_full[:] = e
                box.B_full[:] = b
                for _ in range(12):
                    current = rng.normal(size=box.E.shape)
                    advance(e, b, current, layer)
                    box.step(current)
                    assert_array_equal(e, box.E_full)
                    assert_array_equal(b, box.B_full)

    def test_static_potential_and_reset(self):
        layer = MatchedLayer((6, 7, 8), layers=4)
        x, y, z = np.indices(tuple(n + 2 for n in layer.shape), dtype=float)
        phi = -(x * y + x * z + y * z + x + 2 * y + 3 * z)
        e = layer.load_static(phi)
        b = np.zeros_like(e)
        core = (slice(1, -1),) * 3
        assert_array_equal(
            e[layer.physical], np.array([y + z + 1, x + z + 2, x + y + 3])[(slice(None), *core)]
        )
        initial = e.copy()
        for _ in range(15):
            advance(e, b, None, layer)
        assert_allclose(e, initial, atol=1e-12, rtol=0)
        assert_allclose(b, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            layer.load_static(phi[1:])
        for _ in range(20):
            advance(e, b, current_loop(layer.shape), layer)
        layer.reset()
        e.fill(0)
        b.fill(0)
        advance(e, b, None, layer)
        assert_array_equal(e, 0)
        assert_array_equal(b, 0)

    def test_one_difference_only_changes_its_two_strips(self):
        layer = MatchedLayer((4, 5, 6), layers=4)
        for d in range(3):
            for forward in (True, False):
                diff = np.ones(layer.diff_shape)
                correct = layer.correct_e_difference if forward else layer.correct_b_difference
                correct(diff, component=(d + 1) % 3, axis=d)
                expected = np.zeros(layer.diff_shape[d], dtype=bool)
                lo = 0 if forward else 1
                expected[lo : lo + 3] = True
                expected[-3:] = True
                changed = np.moveaxis(diff, d, 0) != 1
                assert_array_equal(changed, np.broadcast_to(expected[:, None, None], changed.shape))

    def test_input_errors_and_noncontiguous_arrays(self):
        layer = MatchedLayer((4, 5, 6), layers=2)
        with self.assertRaises(ValueError):
            layer.correct_e_difference(np.ones(layer.shape), component=0, axis=1)
        with self.assertRaises(ValueError):
            layer.correct_b_difference(np.ones(layer.diff_shape), component=1, axis=1)
        with self.assertRaises(ValueError):
            layer.restore_pec(np.ones(layer.diff_shape))
        line = NormalChain(4)
        rows = np.ones((3, 6))
        history = np.zeros((3, 3))
        line.faraday(rows[:, ::2], history)
        assert_array_equal(rows[:, 1::2], 1)
        self.assertTrue((rows[:, ::2] < 1).all())

    def test_copy_only_layer_file(self):
        with tempfile.TemporaryDirectory() as td:
            shutil.copyfile(ROOT / "yee_boundary/layer.py", Path(td) / "yee_boundary.py")
            shutil.copyfile(ROOT / "examples/your_solver.py", Path(td) / "your_solver.py")
            # Run isolated from the checkout and disallow loading SciPy.
            code = (
                "import sys, runpy; sys.path.insert(0, '.'); sys.modules['scipy'] = None; "
                "runpy.run_path('your_solver.py', run_name='__main__')"
            )
            out = subprocess.check_output([sys.executable, "-I", "-c", code], cwd=td, text=True)
            self.assertAlmostEqual(float(out.split()[-1]), 0.0241002399, places=9)

    def test_three_steps_against_teaching_example(self):
        # Compare the tridiagonal implementation with the explicit 3x3 system.
        chain = NormalChain(layers=4, dt=0.5)
        h_e, h_plus, h_minus = np.zeros((3, 3))
        for step, expected in enumerate(trace()):
            de, db = np.zeros((2, 3))
            if step == 0:
                de += [1.0, 0.0, -1.0]
                db[:] = [1.0, -0.5, 0.0]
            chain.faraday(de, h_e)
            chain.ampere(db, h_plus, h_minus)
            assert_allclose([de, db, h_e, h_plus, h_minus], expected, atol=2e-15, rtol=1e-14)
