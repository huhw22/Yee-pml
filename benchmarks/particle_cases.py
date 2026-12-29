from __future__ import annotations
from cpml import PmlBox


def clone_cpml(box: PmlBox) -> PmlBox:
    other = PmlBox(box.shape, box.dt, layers=box.layers, reflection=box.reflection)
    other._grid.e[:] = box._grid.e
    other._grid.b[:] = box._grid.b
    for key, derivative in box._memory.items():
        for old_strip, new_strip in zip(derivative.strips, other._memory[key].strips, strict=True):
            new_strip[1][:] = old_strip[1]
    return other
