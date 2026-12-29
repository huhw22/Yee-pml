import numpy as np
from bench_reference import cpml_storage
from boundary import _initialize
from cpml import PmlBox


class FrozenPml(PmlBox):
    def initialize(self, sample):
        g = self._grid
        _initialize(g.e, g.b, tuple(x - 1 for x in g.lo), self.h, sample)
        self.wall = []
        for d in range(3):
            sl = [slice(None)] * 3
            sl[d] = 0
            for c in range(3):
                if c != d:
                    dest = g.E[c][tuple(sl)]
                    self.wall.append((dest, dest.copy()))
        self.original = {}
        for forward in (True, False):
            src = g.e if forward else g.b
            hi, lo = (g.upper, [g.center] * 3) if forward else ([g.center] * 3, g.lower)
            for i in range(3):
                for d in range(3):
                    if d == i:
                        continue
                    component = 3 - d - i
                    diff = src[component][hi[d]] - src[component][lo[d]]
                    rec = self._memory[forward, i, d]
                    rec.reset()
                    self.original[forward, i, d] = [diff[s].copy() for s, *_ in rec.strips]

    def _pec(self):
        for dest, initial in self.wall:
            np.copyto(dest, initial)

    def _modify(self, forward, i, d, diff):
        key = forward, i, d
        for (s, mem, b, a, inv), before in zip(self._memory[key].strips, self.original[key]):
            values = diff[s]
            values -= before
            mem *= b
            mem += a * values
            values *= inv
            values += mem
            values += before

    def _curl(self, forward):
        g = self._grid
        if forward:
            src, dst = g.e, g.B
            hi, lo, factor = g.upper, [g.center] * 3, -self.dt / self.h
        else:
            src, dst = g.b, g.E
            hi, lo, factor = [g.center] * 3, g.lower, self.dt / self.h
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            np.subtract(src[k][hi[j]], src[k][lo[j]], out=g.scratch_j)
            np.subtract(src[j][hi[k]], src[j][lo[k]], out=g.scratch_k)
            self._modify(forward, i, j, g.scratch_j)
            self._modify(forward, i, k, g.scratch_k)
            g.scratch_j -= g.scratch_k
            g.scratch_j *= factor
            dst[i] += g.scratch_j

    def storage(self):
        out = cpml_storage(self)
        offsets = sum(s.nbytes for a in self.original.values() for s in a)
        offsets += sum(s.nbytes for _, s in self.wall)
        out["frozen_initial_derivatives_and_outer_wall_bytes"] = offsets
        out["persistent_total_excluding_scratch_bytes"] += offsets
        out["allocated_solver_arrays_total_bytes"] += offsets
        return out
