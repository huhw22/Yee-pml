import numpy as np
from boundary import E_OFFSETS, B_OFFSETS


def snapshot(packed, halo):
    """A stagger-aware initial sampler for a packed physical+halo six-field snapshot."""

    def read(kind, component, *xyz):
        magnetic = kind == "B"
        offsets = (B_OFFSETS if magnetic else E_OFFSETS)[component]
        index = tuple(np.rint(x - o).astype(int) + halo for x, o in zip(xyz, offsets))
        shape = packed.shape[1:]
        if any(np.min(idx) < 0 or np.max(idx) >= size for idx, size in zip(index, shape)):
            raise ValueError("Requested data beyond supplied snapshot")
        return packed[(component + 3 * magnetic, *index)]

    return read
