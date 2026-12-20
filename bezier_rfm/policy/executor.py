"""Rollout executor of the non-uniform Bézier policy."""

import numpy as np


class NonUniformBezierExecutor:
    """Execute the decoded steps of each chunk (1 .. MAX_STEPS): decoded step i (t + 0.05 (i + 1)) is sent at step k + i."""

    def __init__(self, q0_pos, q0_rot, v0=None, m=1, rest_start=False):
        """Start an episode; the start pose and velocity are kept for the rollout interface only.

        Args:
            q0_pos (np.ndarray): Start position, shape (3,).
            q0_rot (np.ndarray): Start rotation, shape (3, 3).
            v0 (np.ndarray): Start velocity, shape (6,); None means rest.
            m (int): Unused (rollout interface).
            rest_start (bool): Unused (rollout interface).
        """
        self.q_pos, self.q_rot = np.asarray(q0_pos, float), np.asarray(q0_rot, float)
        self.v = np.zeros(6) if v0 is None else np.asarray(v0, float)
        self.k = 0

    def obs_frames(self):
        """Return the observation indices [k - 1, k] (clipped at 0), as the training windows.

        Returns:
            tuple: Frame indices (2,) and obs_dt (0.0).
        """
        return np.array([max(self.k - 1, 0), self.k]), 0.0

    def extra_request(self):
        """Add the current step to each request (used by the oracle).

        Returns:
            dict: step (int).
        """
        return {"step": self.k}

    def step(self, window, last=False):
        """Take all decoded steps of a chunk and move k by their number.

        Args:
            window (dict): actions, shape (n, 7).
            last (bool): Unused (rollout interface).

        Returns:
            tuple: Command indices (n,) and absolute actions (n, 7).
        """
        actions = np.asarray(window["actions"], float)
        idx = np.arange(self.k, self.k + len(actions))
        self.k += len(actions)
        return idx, actions
