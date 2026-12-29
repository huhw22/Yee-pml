"""Independent matrix, stencil, causality and initialization checks."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from examples.pulse import amplitude, source
from examples.reference import Vacuum
from yee_boundary import MatchedYee
from yee_boundary.initial import static_box
from yee_boundary.layer import NormalChain, profile
from yee_boundary.particles import Particle, deposit_charge, deposit_current


class ChainTests(unittest.TestCase):
    def test_mass_and_history_against_dense_system(self):
        rng = np.random.default_rng(782)
        dt = 0.5
        for layers in (2, 3, 6, 12):
            with self.subTest(layers=layers):
                chain = NormalChain(layers, dt)
                lengths, sigma, alpha = profile(layers)
                self.assertEqual(lengths[0], 1.0)
                self.assertEqual(sigma[0], 0.0)
                self.assertTrue(np.all(np.diff(lengths) > 0))
                nodes = np.eye(layers + 1)[:, 1:-1]
                a = (nodes[1:] + nodes[:-1]) / 2
                d = np.diff(nodes, axis=0)
                cp = dt * sigma / (2 + dt * alpha)
                cm = -dt * sigma / (4 * (2 + dt * (alpha + sigma)))
                bp = (2 - dt * alpha) / (2 + dt * alpha)
                bm = (2 - dt * (alpha + sigma)) / (2 + dt * (alpha + sigma))
                mass = a.T @ np.diag(1 + cp) @ a + d.T @ np.diag(0.25 + cm) @ d
                self.assertTrue(np.linalg.eigvalsh(mass).min() > 0)
                h_p, h_m = np.zeros((2, layers, 6))
                p, m = np.zeros((2, layers - 1, 2, 3))
                for _ in range(7):
                    raw = rng.normal(size=p.shape)
                    rhs = raw.reshape(layers - 1, -1) - a.T @ h_p - d.T @ h_m
                    q = np.linalg.solve(mass, rhs)
                    h_p = bp[:, None] * h_p + ((1 + bp) * cp)[:, None] * (a @ q)
                    h_m = bm[:, None] * h_m + ((1 + bm) * cm)[:, None] * (d @ q)
                    chain.ampere(raw, p, m)
                    assert_allclose(raw, q.reshape(raw.shape), atol=2e-15, rtol=2e-14)
                    assert_allclose(p, h_p[1:].reshape(p.shape), atol=2e-15, rtol=2e-14)
                    assert_allclose(m, h_m[1:].reshape(m.shape), atol=2e-15, rtol=2e-14)

    def test_faraday_bilinear_recursion(self):
        rng = np.random.default_rng(204)
        dt = 0.4
        chain = NormalChain(6, dt)
        _, sigma, alpha = profile(6)
        rate = (alpha + sigma)[1:, None, None]
        b = (2 - dt * rate) / (2 + dt * rate)
        c = -sigma[1:, None, None] * dt / (2 + dt * rate)
        h, x, last = np.zeros((3, 5, 3, 4))
        for _ in range(10):
            change = rng.normal(size=h.shape)
            raw = change.copy()
            x = b * x + c * (change + last)
            chain.faraday(raw, h)
            assert_allclose(raw, change + x, atol=2e-15, rtol=2e-14)
            last = change


class FieldTests(unittest.TestCase):
    def test_input_checks_before_update(self):
        for shape, layers, dt in (
            ((5, 5), 3, 0.5),
            ((1, 2, 3), 1, 0.5),
            ((2, 3, 4), 2, 0.6),
            ((2, 3, 4), 2, 0),
        ):
            with self.assertRaises(ValueError):
                MatchedYee(shape, layers=layers, dt=dt)
        box = MatchedYee((5, 6, 7))
        box.E[0, 1, 1, 1] = 1
        with self.assertRaises(ValueError):
            box.step(np.ones((5, 6, 7)))
        assert_array_equal(box.B, 0)

    def test_stationary_charges_and_flux(self):
        for q in (-0.25, -1.0):
            rho = np.zeros((13, 12, 11))
            deposit_charge(rho, [3.25, 5.5, 6.25], 1.0)
            deposit_charge(rho, [9.75, 7.25, 4.5], q)
            box = static_box(rho, layers=4)
            e0 = box.E.copy()
            for _ in range(24):
                box.step()
            de, db = box.divergences()
            assert_allclose(de, rho, atol=3e-15)
            self.assertAlmostEqual(de.sum(), 1 + q, places=13)
            self.assertLess(np.linalg.norm(box.E - e0) / np.linalg.norm(e0), 1e-13)
            assert_allclose(db, 0, atol=1e-15)
            assert_allclose(box.B, 0, atol=1e-15)

    def test_branching_copies_fields_and_memories(self):
        rho = np.zeros((11, 10, 9))
        deposit_charge(rho, [5.2, 4.3, 4.7], 0.02)
        a = static_box(rho, layers=3)
        a.step(source(a.shape))
        for _ in range(12):
            a.step()
        b = a.copy()
        snapshot = b.E.copy()
        a.step()
        assert_array_equal(b.E, snapshot)
        b.step()
        assert_array_equal(a.E_full, b.E_full)
        assert_array_equal(a.B_full, b.B_full)
        for key in a.layer._strips:
            assert_array_equal(a.layer._strips[key], b.layer._strips[key])

    def test_vacuum_window_against_large_periodic_grid(self):
        shape = (5, 6, 7)
        rng = np.random.default_rng(412)
        for steps in (8, 9):
            ref = Vacuum(shape, steps)
            size = tuple(n + 2 * (steps + 1) for n in shape)
            inner = (slice(None),) + (slice(steps + 1, -steps - 1),) * 3
            e = np.zeros((3, *size))
            b = np.zeros_like(e)
            for _ in range(steps):
                j = rng.normal(size=ref.E.shape)
                ref.step(j)
                for src, dest, shift in ((e, b, -1), (b, e, 1)):
                    for i in range(3):
                        d, k = (i + 1) % 3, (i + 2) % 3
                        dest[i] -= 0.5 * (
                            (np.roll(src[k], shift, axis=d) - src[k])
                            - (np.roll(src[d], shift, axis=k) - src[d])
                        )
                e[inner] -= 0.5 * j
                assert_allclose(ref.E, e[inner], atol=3e-15, rtol=1e-14)
                assert_allclose(ref.B, b[inner], atol=3e-15, rtol=1e-14)

    def test_six_face_pulse_and_memory_size(self):
        shape = (14, 12, 10)
        box = MatchedYee(shape, layers=6)
        ref = Vacuum(shape, 52)
        pattern = source(shape)
        nbytes = sum(state.nbytes for state in box.layer._strips.values())
        x, y, z = box.layer.diff_shape
        self.assertEqual(nbytes, 8 * 12 * (box.layers - 1) * (x * y + x * z + y * z))
        err, peak = [], []
        for n in range(52):
            j = amplitude(n) * pattern
            box.step(j)
            ref.step(j)
            de, db = box.divergences()
            self.assertLess(max(abs(de).max(), abs(db).max()), 2e-14)
            err.append(np.linalg.norm(box.E - ref.E))
            peak.append(np.linalg.norm(ref.E))
        self.assertLess(max(err) / max(peak), 1e-3)
        self.assertEqual(nbytes, sum(v.nbytes for v in box.layer._strips.values()))


class ParticleTests(unittest.TestCase):
    def test_smoothed_continuity_across_cells(self):
        rho, target = np.zeros((2, 12, 11, 10))
        start, end = np.array([3.9, 4.2, 5.1]), np.array([5.2, 2.9, 4.35])
        deposit_charge(rho, start, -1.0)
        deposit_charge(target, end, -1.0)
        j = np.zeros((3, *rho.shape))
        deposit_current(j, start, end, 0.5, -1.0)
        div = sum(np.diff(j[d], axis=d, prepend=0.0) for d in range(3))
        assert_allclose(target - rho + 0.5 * div, 0, atol=2e-16)
        self.assertAlmostEqual(rho.sum(), -1.0)
        with self.assertRaises(ValueError):
            deposit_current(j, start, [10, 5, 4], 0.5, -1.0)

    def test_boris_and_six_face_charge_balance(self):
        start = [4.15, 5.35, 6.1]
        rho = np.zeros((14, 13, 12))
        deposit_charge(rho, start, 0.02)
        box = static_box(rho, layers=4)
        p = Particle(start, [0, 0, 0], 0.02)
        for _ in range(20):
            box.step(p.advance(box.E, box.B, box.dt, np.zeros(3)))
            rho.fill(0)
            deposit_charge(rho, p.x, p.charge)
            de, db = box.divergences()
            assert_allclose(de, rho, atol=2e-16)
            assert_allclose(db, 0, atol=2e-16)


if __name__ == "__main__":
    unittest.main()
