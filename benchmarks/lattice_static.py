import numpy as np
from scipy import special


def lattice_green(max_offset, order=128, mass=0.0):
    """(-Delta_d + mass**2)^-1(r,0); no periodic images or neutralizer."""
    p, w = np.polynomial.legendre.leggauss(order)
    x = 0.5 * (p + 1.0)
    t = (x / (1.0 - x)) ** 2
    w = w * x / (1.0 - x) ** 3 * np.exp(-(mass**2) * t)
    coeff = special.ive(np.arange(max_offset + 1)[None, :], 2 * t[:, None])
    return np.einsum("t,tx,ty,tz->xyz", w, coeff, coeff, coeff, optimize=True)


def box_faces(shape):
    """Unique last interior sites P, six sides' outer sites Q, index P for each Q."""
    shape = np.asarray(shape)
    p = np.indices(tuple(shape)).reshape(3, -1).T
    p = p[np.any((p == 0) | (p == shape - 1), axis=1)]
    ghosts, origins = [], []
    for d in range(3):
        for side in (-1, 1):
            indices = np.flatnonzero(p[:, d] == (0 if side < 0 else shape[d] - 1))
            ghost = p[indices].copy()
            ghost[:, d] += side
            ghosts.append(ghost)
            origins.append(indices)
    return p, np.concatenate(ghosts), np.concatenate(origins)
