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


def window_end_handle(g_end, big_g_end, h_last, h_after):
    """Rescale the forward handle at a window's last knot so that rho = 1 there reproduces the last segment.

    Args:
        g_end (np.ndarray): Knot value at the window end, shape (W,).
        big_g_end (np.ndarray): Forward handle of the fit at that knot, shape (W,).
        h_last (np.ndarray): Duration of the window's last segment, shape (W,).
        h_after (np.ndarray): Duration of the fit segment after the window, shape (W,).

    Returns:
        np.ndarray: Stored handle, shape (W,).
    """
    # Same rule as windows.cut_windows for H_K: the mirror of P2 = g - rho (G - g) about g.
    return g_end + h_last / h_after * (big_g_end - g_end)
