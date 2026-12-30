"""H56 non-uniform Bézier chunk data: 10 control tokens with relative times tau per 20 Hz frame, from the local tau0 = 0 window fits
(docs/tool_hang/nonuniform_bezier_rfm_plan.md §3, §5; docs/tool_hang/local_tau0_fit_plan.md)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.fitting import CONTROL_DT as DT
from bezier_rfm.fitting import bezier, gripper
from bezier_rfm.flow_matching.chunk import Z_POS, Z_ROT, ref_pose_from_obs, to_relative_poses
from bezier_rfm.flow_matching.nonuniform_bezier import T_P, NonUniformStats

K = 4  # segments per window: knots q[0..4], handles H1[0..3]
M = 3  # executed segments: stop at the last tick at or before knot 3
H_FLOOR = 0.05  # s, lower bound of a decoded duration
MAX_STEPS = 20  # executed steps per call, upper bound
TICKS = DT * np.arange(1, MAX_STEPS + 1)  # decoded times after t_now, s
KNOTS, HANDLES = np.arange(1, T_P, 2), np.arange(2, T_P, 2)  # token indices of q[0..4] and H1[0..3]


def load_windows(fits_dir, obs, demo_ids):
    """Read the tau0 = 0 local windows of each demo, relative to the latest observed grip-site pose, unnormalized.

    Args:
        fits_dir (Path): Directory of demo_<i>.hdf5 files from scripts/fit_local_windows.py or fit_local_windows_notail.py.
        obs (list): Per demo, observations (L, 53).
        demo_ids (list): Demo indices, same order as obs.

    Returns:
        dict: obs (N, 2, 53), relative pos (N, T_P, 3) in m and rot (N, T_P, 3, 3), grip (N, T_P), tau (N, T_P) in s, demo (N,),
            t (N,), valid_mask (N, T_P) bool, ref_pos (N, 3), ref_rot (N, 3, 3).
    """
    out = {k: [] for k in ("obs", "pos", "rot", "grip", "tau", "demo", "t", "valid_mask")}
    for o, d in zip(obs, demo_ids):
        with h5py.File(fits_dir / f"demo_{d}.hdf5", "r") as f:
            if (f.attrs["k"], f.attrs["m"], f.attrs["t_p"]) != (K, M, T_P):
                raise ValueError(f"demo_{d}: k, m, t_p = {f.attrs['k']}, {f.attrs['m']}, {f.attrs['t_p']}, expected {K}, {M}, {T_P}")
            win = {k: f[k][()].astype(np.float64) for k in ("pos", "rot", "grip", "tau")}
            n = len(win["tau"])
            no_tail = bool(f.attrs.get("no_tail", False))
            # Tail-free files drop the last anchors; s never decreases, so the kept anchors are the prefix 0 .. n - 1.
            if no_tail and not (1 <= n <= len(o) - 1 and np.array_equal(f["t_idx"][()], np.arange(n))):
                raise ValueError(f"demo_{d}: {n} windows with t_idx not 0 .. n - 1 (L = {len(o)})")
            if not no_tail and n != len(o) - 1:
                raise ValueError(f"demo_{d}: {n} windows, expected {len(o) - 1}")
            valid = f["valid_mask"][()] if "valid_mask" in f else np.ones((n, T_P), bool)
        t = np.arange(n)
        out["obs"].append(o[np.stack([np.maximum(t - 1, 0), t], 1)])
        for k, v in (*win.items(), ("demo", np.full(n, d)), ("t", t), ("valid_mask", valid)):
            out[k].append(v)
    w = {k: np.concatenate(v) for k, v in out.items()}
    w["ref_pos"], w["ref_rot"] = ref_pose_from_obs(w["obs"][:, -1])
    w["pos"], w["rot"] = to_relative_poses(w["pos"], w["rot"], w["ref_pos"], w["ref_rot"])
    return w


def fit_stats(obs, w):
    """Fit the scales over valid tokens: one global obs scale, the relative pose scales, and per-token tau mean and std.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Windows from load_windows.

    Returns:
        NonUniformStats: Scales.
    """
    valid = w["valid_mask"]
    theta = Rotation.from_matrix(w["rot"][valid]).magnitude()
    # Masked mean and std in the same operation order as np.mean / np.std, so an all-True mask gives the same bits.
    count = valid.sum(0)
    mean = np.where(valid, w["tau"], 0.0).sum(0) / count
    dev = w["tau"] - mean
    std = np.sqrt(np.where(valid, dev * dev, 0.0).sum(0) / count)
    # A constant token (tau(q[0]) = 0 in local windows) gets std 1, so its normalized value is 0, not NaN.
    return NonUniformStats(obs_scale=np.abs(np.concatenate(obs)).max(),
                           pos_scale=np.percentile(np.abs(w["pos"][valid]), 99, axis=0) / Z_POS,
                           rot_scale=np.percentile(theta, 99) / Z_ROT, tau_mean=mean, tau_std=np.where(std < 1e-8, 1.0, std))


def normalize(w, stats):
    """Scale windows: obs by obs_scale, relative positions by pos_scale (no shift), gripper unscaled, tau by its per-token z-score.

    Args:
        w (dict): Windows from load_windows.
        stats (NonUniformStats): Scales.

    Returns:
        dict: Same keys as w; obs, pos, rot, grip, tau float32.
    """
    out = dict(w)
    out["obs"] = (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)
    out["pos"] = (w["pos"] / np.asarray(stats.pos_scale, np.float64)).astype(np.float32)
    out["rot"] = w["rot"].astype(np.float32)
    out["grip"] = w["grip"].astype(np.float32)
    out["tau"] = ((w["tau"] - np.asarray(stats.tau_mean, np.float64)) / np.asarray(stats.tau_std, np.float64)).astype(np.float32)
    return out


def unnormalize_pos(pos, stats):
    """Map normalized relative positions back to metres.

    Args:
        pos (np.ndarray): Normalized relative positions, shape (..., 3).
        stats (NonUniformStats): Scales.

    Returns:
        np.ndarray: Relative positions in m, shape (..., 3), float64.
    """
    return np.asarray(pos, np.float64) * np.asarray(stats.pos_scale, np.float64)


def unnormalize_tau(tau, stats):
    """Map normalized tau back to seconds.

    Args:
        tau (np.ndarray): Normalized tau, shape (n, T_P).
        stats (NonUniformStats): Scales.

    Returns:
        np.ndarray: tau in s, shape (n, T_P), float64.
    """
    return np.asarray(tau, np.float64) * np.asarray(stats.tau_std, np.float64) + np.asarray(stats.tau_mean, np.float64)


def plan_steps(tau, m=M):
    """Turn the knot times of each window into the spline start, durations and number of executed steps.

    Args:
        tau (np.ndarray): tau in s, shape (n, T_P).
        m (int): Executed segments per call.

    Returns:
        tuple: tau0 (n,), durations h (n, K) after the floor, executed steps (n,), raw durations (n, K) before the floor.
    """
    tau_q = np.asarray(tau, np.float64)[:, KNOTS]
    # Anchor first, so that a positive tau(q[0]) does not move the later knots.
    tau0 = np.minimum(tau_q[:, 0], 0.0)
    raw = np.concatenate([(tau_q[:, 1] - tau0)[:, None], np.diff(tau_q[:, 1:], axis=1)], 1)
    h = np.maximum(raw, H_FLOOR)
    t_exec = tau0 + h[:, :m].sum(1)
    # Ticks 0.05 (i + 1) <= t_exec; the tolerance keeps a tick that lies on knot m.
    n = np.clip(np.floor(t_exec / DT + 1e-6).astype(int), 1, MAX_STEPS)
    return tau0, h, n, raw


def _tick_times(h, tau0, xp=np, m=M):
    # Spline times of the MAX_STEPS ticks, inside the executed segments 0 .. m - 1.
    return xp.clip(xp.asarray(TICKS, h.dtype)[None] - tau0[:, None], 0.0, h[:, :m].sum(1, keepdims=True))


def decode_steps(pos, rot, h, tau0, m=M):
    """Decode the poses of each window at the MAX_STEPS ticks t_now + 0.05 .. t_now + 1.0 s.

    Args:
        pos (jnp.ndarray): Token positions, shape (n, T_P, 3).
        rot (jnp.ndarray): Token rotations, shape (n, T_P, 3, 3).
        h (jnp.ndarray): Durations, shape (n, K).
        tau0 (jnp.ndarray): Spline start times, shape (n,).
        m (int): Executed segments per call (static under jit).

    Returns:
        tuple: Positions (n, MAX_STEPS, 3) and rotations (n, MAX_STEPS, 3, 3); rows past the executed steps are clipped.
    """
    h, tau0 = jnp.asarray(h, pos.dtype), jnp.asarray(tau0, pos.dtype)
    t = _tick_times(h, tau0, jnp, m)

    def one(p, r, hh, tt):
        # Dummy H1[4] = q[4]: it shapes only segment 3, which is never evaluated; rho_3 = h_2 / h_3 stays exact.
        c = bezier.Controls(p[KNOTS], r[KNOTS], jnp.concatenate([p[HANDLES], p[-1:]]), jnp.concatenate([r[HANDLES], r[-1:]]))
        return bezier.decode(c, hh, tt)

    return jax.vmap(one)(pos, rot, h, t)


def decode_grip(grip, h, tau0, m=M):
    """Decode the gripper channel of each window at the MAX_STEPS ticks.

    Args:
        grip (np.ndarray): Gripper tokens, shape (n, T_P).
        h (np.ndarray): Durations, shape (n, K).
        tau0 (np.ndarray): Spline start times, shape (n,).
        m (int): Executed segments per call.

    Returns:
        np.ndarray: Gripper values, shape (n, MAX_STEPS).
    """
    grip, t = np.asarray(grip, np.float64), _tick_times(np.asarray(h), np.asarray(tau0), m=m)
    return np.stack([gripper.decode(c[KNOTS], np.r_[c[HANDLES], c[-1]], hh, tt) for c, hh, tt in zip(grip, np.asarray(h), t)])
