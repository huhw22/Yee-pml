import numpy as np
from scipy.linalg import eigh


def axis_operator(n, links, capacities, centered):
    """Nodal unknowns between grounded PEC endpoints. K v = lambda M v."""
    layers = len(links)
    edge_lengths = np.r_[links[::-1], np.ones(n), links]
    interior = len(edge_lengths) - 1
    difference = np.diff(np.eye(interior + 2), axis=0)[:, 1:-1]
    stiffness = difference.T @ ((1 / edge_lengths)[:, None] * difference)
    if centered:
        average = ((np.eye(interior + 2)[1:] + np.eye(interior + 2)[:-1]) * 0.5)[:, 1:-1]
        mass = average.T @ (edge_lengths[:, None] * average) + 0.25 * stiffness
    else:
        node_lengths = np.r_[capacities[::-1], np.ones(n + 1), capacities]
        mass = np.diag(node_lengths)
    eigvals, basis = eigh(stiffness, mass)
    assert len(eigvals) == n + 2 * layers - 1 and min(eigvals) > 0
    return eigvals, basis, mass, stiffness
