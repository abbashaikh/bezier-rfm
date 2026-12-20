"""Speed weight of the segment clock."""

import numpy as np

from bezier_rfm.fitting import CONTROL_DT


def speed_weight(actions, v0=0.02, smooth=5):
    """Return the weight 1 / (v + v0) of the smoothed commanded linear speed v.

    Args:
        actions (np.ndarray): Absolute actions, shape (N, 7).
        v0 (float): Speed offset, m/s.
        smooth (int): Length of the moving-average window, steps.

    Returns:
        np.ndarray: Weight per action, shape (N,).
    """
    kernel = np.ones(smooth) / smooth
    v = np.linalg.norm(np.gradient(actions[:, :3], CONTROL_DT, axis=0), axis=1)
    v = np.convolve(np.pad(v, smooth // 2, mode="edge"), kernel, mode="valid")
    return 1.0 / (v + v0)
