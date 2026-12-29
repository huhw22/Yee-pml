import numpy as np
from bench_common import MASS, OMEGA, Q

ENTRANCE = 9.05
FRINGE = 1.5
PLATEAU_END = 14.0
V = 0.3
GAMMA = 1.0 / np.sqrt(1.0 - V**2)
PLATEAU_BZ = -GAMMA * MASS * OMEGA / Q


def smoothstep(x):
    v = np.clip(x, 0.0, 1.0)
    return v**3 * (10.0 + v * (-15.0 + 6.0 * v))


def profile(x):
    return smoothstep((x - ENTRANCE) / FRINGE) - smoothstep((x - PLATEAU_END) / FRINGE)


def guide_b(position):
    return np.array([0.0, 0.0, PLATEAU_BZ * profile(position[0])])
