"""Error-driven knot insertion (E-fit, FITPACK rule as in the B-spline Policy), for the knot-placement comparisons (H26, H44)."""

import numpy as np
from scipy.interpolate import make_lsq_spline
from scipy.spatial.transform import Rotation

from bezier_rfm.fitting.knots import CONTROL_DT


def euclidean_proxy(actions):
    """Return [p, 2q] with a sign-continuous unit quaternion, so that 2|dq| is about the rotation angle.

    Args:
        actions (np.ndarray): Absolute actions, shape (N, 7).

    Returns:
        np.ndarray: Proxy data, shape (N, 7).
    """
    q = Rotation.from_rotvec(actions[:, 3:6]).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return np.concatenate([actions[:, :3], 2.0 * q], axis=1)


def c1_residuals(y, knot_idx):
    """Fit a C1 cubic spline (double interior knots) by least squares and return the per-step squared error.

    Args:
        y (np.ndarray): Data on the action grid, shape (N, d).
        knot_idx (np.ndarray): Sorted knot indices on the grid, including 0 and N-1, shape (K+1,).

    Returns:
        np.ndarray: Squared error per step, summed over d, shape (N,).
    """
    x = CONTROL_DT * np.arange(len(y))
    tk = x[knot_idx]
    t = np.concatenate([[tk[0]] * 4, np.repeat(tk[1:-1], 2), [tk[-1]] * 4])
    spline = make_lsq_spline(x, y, t, k=3)
    return np.sum((spline(x) - y) ** 2, axis=1)


def error_knots(y, k, h_min=0.15, allow_short=False):
    """Insert knots one at a time where the interval error sum is largest (FITPACK rule) until there are k segments.

    Args:
        y (np.ndarray): Data on the action grid, shape (N, d).
        k (int): Number of segments.
        h_min (float): Shortest segment, s.
        allow_short (bool): Stop early instead of raising if every interval is shorter than 2 * h_min.

    Returns:
        np.ndarray: Segment durations h (s), shape (K,).
    """
    n_min = int(round(h_min / CONTROL_DT))
    knots = np.array([0, len(y) - 1])
    while len(knots) - 1 < k:
        r = c1_residuals(y, knots)
        # Interval j holds the steps knots[j] <= i < knots[j+1]; the last step belongs to the last interval.
        sums = np.add.reduceat(r[:-1], knots[:-1])
        sums[-1] += r[-1]
        # The new knot is the middle grid step of the interval (fpknot); both halves must keep h >= h_min.
        sums[np.diff(knots) < 2 * n_min] = -np.inf
        j = int(np.argmax(sums))
        if not np.isfinite(sums[j]):
            if allow_short:
                break
            raise ValueError("no interval can be split without breaking h_min")
        knots = np.insert(knots, j + 1, (knots[j] + knots[j + 1]) // 2)
    return CONTROL_DT * np.diff(knots)
