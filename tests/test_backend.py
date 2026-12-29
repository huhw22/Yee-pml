"""Parity between the readable implementation and the optional compiled filters."""

import unittest
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from yee_boundary import MatchedLayer, MatchedYee


class BackendTests(unittest.TestCase):
    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            MatchedYee((5, 6, 7), backend="other")

    def test_adjacent_common_mode_cancellation(self):
        # The opposite histories cancel exactly. Subtracting one at a time
        # would round away the small physical signal at the second node.
        backends = ("numpy", "numba") if find_spec("numba") else ("numpy",)
        for backend in backends:
            with self.subTest(backend=backend):
                layer = MatchedLayer((4, 5, 6), layers=3, backend=backend)
                _, hp, _ = layer._strips[1, 0, 1]
                hp[0], hp[1] = 2.0, -2.0
                diff = np.zeros(layer.diff_shape)
                signal = 2.0**-54
                diff[-2], diff[-1] = 1.0, signal
                layer.correct_b_difference(diff, component=1, axis=0)
                assert_array_equal(diff[-1], signal * layer.chain.inv_diag[-1])

    @unittest.skipUnless(find_spec("numba"), "requires the fast extra")
    def test_both_half_steps_and_memories(self):
        rng = np.random.default_rng(312)
        shape = (7, 5, 9)
        for layers in (2, 4, 12):
            boxes = [
                MatchedYee(shape, layers=layers, dt=0.47, backend=name)
                for name in ("numpy", "numba")
            ]
            phi = rng.normal(size=tuple(n + 2 for n in shape))
            for box in boxes:
                box.E_full[:] = box.layer.load_static(phi)
            a, b = boxes
            for _ in range(20):
                current = rng.normal(size=a.E.shape)
                for box in boxes:
                    box.step(current)
                assert_allclose(a.E_full, b.E_full, atol=2e-13, rtol=0)
                assert_allclose(a.B_full, b.B_full, atol=2e-13, rtol=0)
            for key, state in a.layer._strips.items():
                assert_allclose(state, b.layer._strips[key], atol=2e-13, rtol=0)
            branch = b.copy()
            self.assertEqual(branch.layer.backend, "numba")
            branch.step()
            b.step()
            assert_array_equal(branch.E_full, b.E_full)

    @unittest.skipUnless(find_spec("numba"), "requires the fast extra")
    def test_strided_external_views(self):
        layers = [MatchedLayer((7, 6, 5), layers=3, backend=name) for name in ("numpy", "numba")]
        rng = np.random.default_rng(74)
        for axis in range(3):
            for half in ("correct_e_difference", "correct_b_difference"):
                x, y, z = layers[0].diff_shape
                first = rng.normal(size=(x, y, 2 * z))
                second = first.copy()
                for layer, buf in zip(layers, (first, second), strict=True):
                    getattr(layer, half)(buf[:, :, ::2], component=(axis + 1) % 3, axis=axis)
                assert_allclose(first, second, atol=2e-14, rtol=0)
