"""Receding executor of joint RFM windows (plan.md 12): poses as Executor, gripper from the 1D spline channel."""

import numpy as np

from bezier_rfm.datasets.windows import CONTROL_DT
from bezier_rfm.fitting import gripper
from bezier_rfm.policy.executor import Executor


class JointExecutor(Executor):
    """Executor that also carries the gripper value and slope at the handover knot."""

    def __init__(self, q0_pos, q0_rot, v0=None, t0=0.0, m=1, rest_start=False, g0=-1.0, gv0=0.0):
        """Start at a pose, velocity and gripper state at time t0.

        Args:
            q0_pos (np.ndarray): Start position, shape (3,).
            q0_rot (np.ndarray): Start rotation, shape (3, 3).
            v0 (np.ndarray): Start velocity, shape (6,); None means rest.
            t0 (float): Time of the start knot in s.
            m (int): Segments executed per window.
            rest_start (bool): Command i is sent at t = 0.05 (i + 1) (rest-start fits); else at t = 0.05 i.
            g0 (float): Start gripper value (-1 is open).
            gv0 (float): Start gripper slope in 1/s.

        Returns:
            None: Nothing.
        """
        super().__init__(q0_pos, q0_rot, v0, t0, m, rest_start)
        self.g, self.gv = float(g0), float(gv0)

    def extra_request(self):
        """Return the gripper start state for the next window request.

        Args:
            None: Nothing.

        Returns:
            dict: g0 () and gv0 ().
        """
        return {"g0": np.float32(self.g), "gv0": np.float32(self.gv)}

    def step(self, window, last=False):
        """Execute the first m segments of a window (all segments when last) and move the start knot to knot m.

        Args:
            window (dict): Window poses, z, logits, grip_g (K,) and grip_G (K,) (see joint.executor_window).
            last (bool): Execute the whole window and close the end time.

        Returns:
            tuple: Command indices (M,) and absolute actions (M, 7).
        """
        t_start = self.t
        # The base step reads gripper samples; a placeholder is overwritten below with the spline channel.
        idx, cmds = super().step({**window, "gripper": np.zeros(len(window["logits"]))}, last)
        h = self.log[-1]["h"]
        g = np.r_[self.g, window["grip_g"]]
        # G_0 = g_0 + (h_1 / 3) gv0, as H_0 = exp_q0((h_1 / 3) v0).
        big_g = np.r_[self.g + h[0] / 3 * self.gv, window["grip_G"]]
        t_rel = CONTROL_DT * (idx + self.shift) - t_start
        cmds[:, 6] = np.where(gripper.decode(g, big_g, h, t_rel) > 0, 1.0, -1.0)
        self.log[-1].update({"grip_g": g, "grip_G": big_g})
        # Hand the channel value and slope at knot m to the next window; for knot m the next duration is h_m.
        k = len(h) if last else self.m
        h_next = h[k] if k < len(h) else h[-1]
        self.g, self.gv = g[k], 3 * (big_g[k] - g[k]) / h_next
        return idx, cmds
