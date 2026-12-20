"""Knot placement by the speed-rule segment clock."""

import numpy as np

from bezier_rfm.fitting import CONTROL_DT


def clock_h(w, c, h_min=0.15):
    """Place knots at the integer ticks of the segment clock ds/dt = min(w, c/h_min) / c.

    Args:
        w (np.ndarray): Weight per action, shape (N,).
        c (float): Global clock constant.
        h_min (float): Shortest segment, s.

    Returns:
        np.ndarray: Segment durations h (s), shape (K,).
    """
    t = CONTROL_DT * np.arange(len(w))
    rate = np.minimum(w, c / h_min) / c
    s = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * CONTROL_DT)])
    # The clock ends between two ticks; K = round(s(T)), and the clock is rescaled so that s(T) = K.
    k = max(1, int(round(s[-1])))
    tau = np.interp(s[-1] * np.arange(1, k) / k, s, t)
    return np.diff(np.concatenate([[0.0], tau, [t[-1]]]))


def step_density(h, n):
    """Return the knot density 1/h of the segment that contains each action step.

    Args:
        h (np.ndarray): Segment durations (s), shape (K,).
        n (int): Number of action steps N.

    Returns:
        np.ndarray: Segments per second at each step, shape (N,).
    """
    tau = np.concatenate([[0.0], np.cumsum(h)])
    k = np.clip(np.searchsorted(tau, CONTROL_DT * np.arange(n), side="right") - 1, 0, len(h) - 1)
    return 1.0 / h[k]
