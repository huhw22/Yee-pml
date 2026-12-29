"""One normal line, four links, three time steps. Run with Python and NumPy alone.

    node      0 ----- 1 ----- 2 ----- 3 ----- 4
    link       vacuum    2       3       4
    dE                  [0]     [1]     [2]
    dB               [0]     [1]     [2]     PEC

The two differences are prescribed separately so we can see each filter work.
"""

import numpy as np


def trace():
    dt = 0.5

    # Only links 2, 3, 4 carry memory. Choose their static stretches.
    v_max = np.sqrt(8 / 12)
    v_min = 0.01 / np.sqrt(4 + 0.01**2)
    edges = np.geomspace(v_max, v_min, 4)
    length = 1 / np.sqrt(edges[:-1] * edges[1:])
    sigma = 2 * np.sqrt(3)
    alpha = sigma / (length - 1)

    # Bilinear time filters for 1/S, S and 1/(4S).
    b_e = (2 - dt * (alpha + sigma)) / (2 + dt * (alpha + sigma))
    c_e = -dt * sigma / (2 + dt * (alpha + sigma))
    b_plus = (2 - dt * alpha) / (2 + dt * alpha)
    c_plus = dt * sigma / (2 + dt * alpha)
    b_minus, c_minus = b_e, c_e / 4

    # For nodes [q1, q2, q3] with q4 = 0, take link averages and differences.
    A = 0.5 * np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]])
    D = np.array([[-1, 1, 0], [0, -1, 1], [0, 0, -1]])
    # The vacuum contribution of all four links is the identity.
    M = np.eye(3) + A.T @ np.diag(c_plus) @ A + D.T @ np.diag(c_minus) @ D

    h_e, h_plus, h_minus = np.zeros((3, 3))
    results = []
    for step in range(3):
        # A single pulse. After step 0 the input vanishes.
        de = np.zeros(3)
        db = np.zeros(3)
        if step == 0:
            de += [1.0, 0.0, -1.0]
            db[:] = [1.0, -0.5, 0.0]

        # Faraday half-step. Apply the inverse stretch to the input difference.
        de_corrected = (1 + c_e) * de + h_e
        h_e = b_e * h_e + (1 + b_e) * c_e * de

        # Ampere step. Solve for the nodes before updating either history.
        rhs = db - A.T @ h_plus - D.T @ h_minus
        db_corrected = np.linalg.solve(M, rhs)
        h_plus = b_plus * h_plus + (1 + b_plus) * c_plus * (A @ db_corrected)
        h_minus = b_minus * h_minus + (1 + b_minus) * c_minus * (D @ db_corrected)

        results.append([de_corrected, db_corrected, h_e, h_plus, h_minus])
    return np.array(results)


if __name__ == "__main__":
    for n, values in enumerate(trace()):
        print(f"step {n}")
        for name, row in zip(("dE", "dB", "h_E", "h_+", "h_-"), values, strict=True):
            print(f"  {name:3}  " + "  ".join(f"{v:+.10f}" for v in row))
