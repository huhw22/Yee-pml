import numpy as np


def divergence(box, electric):
    field = box._grid.E if electric else box._grid.B
    interior = box._physical[1:]
    out = np.zeros(box.shape)
    direction = -1 if electric else 1
    for axis, section in enumerate(interior):
        adjacent = list(interior)
        adjacent[axis] = slice(section.start + direction, section.stop + direction)
        out += direction * (field[(axis, *adjacent)] - field[(axis, *interior)]) / box.h
    return out
