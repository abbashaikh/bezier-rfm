"""1D cubic Bézier gripper channel on the pose knot times, with the same C1 duration-ratio rule as the poses (H40)."""

import numpy as np


def decode(g, big_g, h, t):
    """Evaluate the gripper channel at times in seconds.

    Args:
        g (np.ndarray): Knot values g_0..g_K, shape (K + 1,).
        big_g (np.ndarray): Forward handles G_0..G_K, shape (K + 1,).
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Times from knot 0 in [0, sum(h)], shape (M,).

    Returns:
        np.ndarray: Channel values, shape (M,).
    """
    g, big_g, h, t = (np.asarray(a, float) for a in (g, big_g, h, t))
    tau = np.r_[0.0, np.cumsum(h)]
    k = np.clip(np.searchsorted(tau, t, side="right") - 1, 0, len(h) - 1)
    u = np.clip((t - tau[k]) / h[k], 0.0, 1.0)
    # rho_k = h_k / h_{k+1}, with h_K := h_{K-1}; incoming control P2 = g_{k+1} - rho (G_{k+1} - g_{k+1}).
    rho = h / np.r_[h[1:], h[-1:]]
    p2 = g[k + 1] - rho[k] * (big_g[k + 1] - g[k + 1])
    return (1 - u) ** 3 * g[k] + 3 * u * (1 - u) ** 2 * big_g[k] + 3 * u**2 * (1 - u) * p2 + u**3 * g[k + 1]


def design(h, t):
    """Return the matrix that maps the gripper controls (g_0..g_K, G_0..G_K) to the channel values at times t.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Times relative to knot 0, in [0, sum(h)], shape (M,).

    Returns:
        np.ndarray: Design matrix, shape (M, 2 (K + 1)).
    """
    k_seg = len(h)
    tau = np.concatenate([[0.0], np.cumsum(h)])
    k = np.clip(np.searchsorted(tau, t, side="right") - 1, 0, k_seg - 1)
    u = np.clip((t - tau[k]) / h[k], 0.0, 1.0)
    # Same C1 rule as the poses: rho_k = h_k / h_{k+1}, with h_K := h_{K-1}, and P2 = g_{k+1} - rho_k (G_{k+1} - g_{k+1}).
    rho = h / np.concatenate([h[1:], h[-1:]])
    b = np.stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u**2 * (1 - u), u**3], axis=1)
    a = np.zeros((len(t), 2 * (k_seg + 1)))
    rows = np.arange(len(t))
    g, big_g = k, k_seg + 1 + k
    a[rows, g] += b[:, 0]
    a[rows, big_g] += b[:, 1]
    a[rows, g + 1] += b[:, 2] * (1 + rho[k]) + b[:, 3]
    a[rows, big_g + 1] += -b[:, 2] * rho[k]
    return a


def ramp(command, t, sigma):
    """Return the raw ±1 commands smoothed with a tanh step around each switch.

    Args:
        command (np.ndarray): Raw gripper commands, shape (M,).
        t (np.ndarray): Command times in s, shape (M,).
        sigma (float): tanh time scale in s.

    Returns:
        np.ndarray: Smoothed target, shape (M,).
    """
    out = np.full(len(t), command[0], float)
    for j in np.flatnonzero(np.diff(command)) + 1:
        # The switch sits halfway between the last old command and the first new one.
        t_s = 0.5 * (t[j - 1] + t[j])
        out += (command[j] - command[j - 1]) * 0.5 * (1 + np.tanh((t - t_s) / sigma))
    return out


def fit_grip_controls(h, t, target, fix_g0, prior, reg):
    """Fit the gripper controls by least squares with a ridge pull toward prior values, optionally with G_0 = g_0.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Target times relative to knot 0, shape (M,).
        target (np.ndarray): Target values, shape (M,).
        fix_g0 (bool): Whether the first handle equals the first knot value.
        prior (np.ndarray): Prior values of (g_0..g_K, G_0..G_K), shape (2 (K + 1),).
        reg (float): Ridge weight per control.

    Returns:
        tuple: Knot values g, shape (K + 1,), and handles G, shape (K + 1,).
    """
    k1 = len(h) + 1
    # g_K and G_K appear only in the last segment, which can hold 1-2 rows; without the ridge they can reach |g| ~ 1e4.
    a = np.concatenate([design(h, t), np.sqrt(reg) * np.eye(2 * k1)])
    b = np.concatenate([target, np.sqrt(reg) * prior])
    if fix_g0:
        # G_0 = g_0: merge the G_0 column into the g_0 column and solve without it.
        a[:, 0] += a[:, k1]
        a = np.delete(a, k1, axis=1)
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    if fix_g0:
        x = np.insert(x, k1, x[0])
    return x[:k1], x[k1:]
