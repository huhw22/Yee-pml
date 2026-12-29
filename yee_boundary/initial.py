"""Static initialization from a compact nodal charge on the infinite lattice."""

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ive

from .layer import MatchedYee


def _green(extent, order=144):
    """Lattice (-Delta)^-1 via three scaled Bessel factors, t=(x/(1-x))^2."""
    p, weights = np.polynomial.legendre.leggauss(order)
    x = (p + 1) / 2
    t = (x / (1 - x)) ** 2
    weights *= x / (1 - x) ** 3
    bessel = ive(np.arange(extent)[None, :], 2 * t[:, None])
    return np.einsum("t,tx,ty,tz->xyz", weights, bessel, bessel, bessel, optimize=True)


def static_box(rho, *, layers=12, dt=0.5, backend="numpy"):
    """Start a stationary distribution. No periodic copies or uniform background."""
    rho = np.asarray(rho, dtype=float)
    if not np.isfinite(rho).all():
        raise ValueError("rho must be finite")
    box = MatchedYee(rho.shape, layers=layers, dt=dt, backend=backend)
    # The field and its normal traces only need a one-node collar.
    source = np.pad(rho, 1)
    green = _green(max(source.shape))
    offsets = np.ix_(*(np.abs(np.arange(1 - n, n)) for n in source.shape))
    phi = fftconvolve(source, green[offsets], mode="same")
    box.E_full[:] = box.layer.load_static(phi)
    return box
