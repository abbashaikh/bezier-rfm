"""Extend one demo's actions with geodesic braking actions and hold poses before the fit (plan section 10, T2-pre)."""

import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.fitting import CONTROL_DT


def end_velocity(actions, n_end=3):
    """Return the mean linear and body-frame angular velocity of the last n_end action steps.

    Args:
        actions (np.ndarray): Absolute actions, shape (N, 7).
        n_end (int): Number of step velocities to average.

    Returns:
        np.ndarray: Linear (m/s) and body-frame angular (rad/s) velocity, shape (6,).
    """
    a = actions[-(n_end + 1):]
    rot = Rotation.from_rotvec(a[:, 3:6])
    v = np.diff(a[:, :3], axis=0) / CONTROL_DT
    w = (rot[:-1].inv() * rot[1:]).as_rotvec() / CONTROL_DT
    return np.r_[v.mean(axis=0), w.mean(axis=0)]


def brake_and_hold(actions, n_hold, a_max=0.8, alpha_max=1.0, n_end=3):
    """Append 20 Hz actions that brake along one geodesic from the end velocity to rest, then hold the stop pose.

    Args:
        actions (np.ndarray): Absolute actions, shape (N, 7).
        n_hold (int): Number of hold actions after the stop.
        a_max (float): Linear deceleration cap, m/s^2.
        alpha_max (float): Angular deceleration cap, rad/s^2.
        n_end (int): Number of step velocities in the end-velocity mean.

    Returns:
        tuple: Augmented actions, shape (N + n_brake + n_hold, 7), and a dict with v_end (6,), t_b, n_brake, n_hold.
    """
    vel = end_velocity(actions, n_end)
    t_b = max(np.linalg.norm(vel[:3]) / a_max, np.linalg.norm(vel[3:]) / alpha_max)
    # Brake samples strictly before the stop; the stop pose itself is the first hold sample.
    n_brake = int(np.ceil(t_b / CONTROL_DT - 1e-9)) - 1 if t_b > 0 else 0
    tau = CONTROL_DT * np.arange(1, n_brake + n_hold + 1)
    # d'(tau) = 1 - tau / t_b until the stop, so both channels reach zero speed together at t_b.
    tau = np.minimum(tau, t_b)
    d = tau - tau**2 / (2 * t_b) if t_b > 0 else np.zeros_like(tau)
    last = actions[-1]
    pos = last[:3] + d[:, None] * vel[:3]
    rot = Rotation.from_rotvec(last[3:6]) * Rotation.from_rotvec(d[:, None] * vel[3:])
    tail = np.concatenate([pos, rot.as_rotvec(), np.full((len(d), 1), last[6])], axis=1)
    return np.concatenate([actions, tail]), {"v_end": vel, "t_b": float(t_b), "n_brake": n_brake, "n_hold": int(n_hold)}
