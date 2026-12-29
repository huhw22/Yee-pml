"""Exercise the straight-history calculation independently of the layer."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from examples.pair import guide
from yee_boundary._spectrum import DT, SPEED, vacuum_history
from yee_boundary.particles import deposit_current


class HistoryTests(unittest.TestCase):
    def test_vacuum_leapfrog_and_period_wrap(self):
        shape = (12, 12, 12)
        start = np.array([5.25, 6.35, 7.15])
        frames = vacuum_history(shape, start, 0.02, [0, 1, 19, 20], order=72)
        core = (slice(1, -1),) * 3
        for frame, step in ((0, 0), (2, 19)):
            old, new = frames[frame : frame + 2]
            j = np.zeros((3, *shape))
            x0 = start + [step * DT * SPEED, 0, 0]
            x1 = start + [(step + 1) * DT * SPEED, 0, 0]
            deposit_current(j, x0, x1, DT, 0.02)
            for i in range(3):
                a, b = (i + 1) % 3, (i + 2) % 3
                da = np.roll(old[b], -1, axis=a) - old[b]
                db = np.roll(old[a], -1, axis=b) - old[a]
                b_next = old[i + 3] - DT * (da - db)
                assert_allclose(new[i + 3][core], b_next[core], atol=2e-16, rtol=0)
                da = new[b + 3] - np.roll(new[b + 3], 1, axis=a)
                db = new[a + 3] - np.roll(new[a + 3], 1, axis=b)
                e_next = old[i][core] + DT * ((da - db)[core] - j[i])
                assert_allclose(new[i][core], e_next, atol=2e-16, rtol=0)

    def test_guide_timing(self):
        for shift in (0, 26):
            first = next(n for n in range(30) if guide(5.25 + shift + n * DT * SPEED, shift)[2])
            self.assertEqual(first, 26)
