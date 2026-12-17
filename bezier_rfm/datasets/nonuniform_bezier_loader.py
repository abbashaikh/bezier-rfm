"""H56 non-uniform Bézier chunk data: 10 control tokens with relative times tau per 20 Hz frame from one S-fit per demo
(docs/tool_hang/nonuniform_bezier_rfm_plan.md §3, §5)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.fitting import bezier, gripper
from bezier_rfm.flow_matching.nonuniform_bezier import T_P, NonUniformStats

K = 4  # segments per window: knots q[0..4], handles H1[0..3]
M = 3  # executed segments: stop at the last tick at or before knot 3
DT = 0.05
H_FLOOR = 0.05  # s, lower bound of a decoded duration
MAX_STEPS = 20  # executed steps per call, upper bound
TICKS = DT * np.arange(1, MAX_STEPS + 1)  # decoded times after t_now, s
KNOTS, HANDLES = np.arange(1, T_P, 2), np.arange(2, T_P, 2)  # token indices of q[0..4] and H1[0..3]
FIT_KEYS = ("q_pos", "q_rot", "H_pos", "H_rot", "grip_g", "grip_G", "h")


def load_fits(fits_dir, demo_ids):
    """Read the g0 S-fit controls and durations of each demo.

    Args:
        fits_dir (Path): Directory of demo_<i>_g0.hdf5 files.
        demo_ids (list): Demo indices.

    Returns:
        list: Per demo, a dict keyed by FIT_KEYS, float64.
    """
    fits = []
    for i in demo_ids:
        with h5py.File(fits_dir / f"demo_{i}_g0.hdf5", "r") as f:
            if f.attrs["t0"] != 0.0 or not f.attrs["rest_start"]:
                raise ValueError(f"demo_{i}_g0: not a rest-start fit with t0 = 0")
            fits.append({k: f[k][()].astype(np.float64) for k in FIT_KEYS})
    return fits


def make_windows(obs, fits, demo_ids):
    """Cut every frame t = 0 .. L - 2 into a 10-token control window with relative times, unnormalized.

    Args:
        obs (list): Per demo, observations (L, 53).
        fits (list): Fits from load_fits, same order as obs.
        demo_ids (list): Demo indices, same order as obs.

    Returns:
        dict: obs (N, 2, 53), pos (N, T_P, 3) in m, rot (N, T_P, 3, 3), grip (N, T_P), tau (N, T_P) in s, demo (N,), t (N,),
            valid_mask (N, T_P) bool.
    """
    out = {k: [] for k in ("obs", "pos", "rot", "grip", "tau", "demo", "t", "valid_mask")}
    for o, fit, d in zip(obs, fits, demo_ids):
        n = len(o) - 1
        t = np.arange(n)
        t_now, h = DT * t, fit["h"]
        t_knot = np.r_[0.0, np.cumsum(h)]
        # Active segment j: t_knot[j] <= t_now < t_knot[j + 1]; the tolerance keeps a knot on a tick in its own segment.
        j = np.searchsorted(t_knot, t_now + 1e-9, side="right") - 1
        idx = j[:, None] + np.arange(K + 1)
        if idx.max() >= len(t_knot):
            raise ValueError(f"demo_{d}_g0: window needs knot {idx.max()}, fit has {len(t_knot)}")
        q_p, q_r, q_g = fit["q_pos"][idx], fit["q_rot"][idx], fit["grip_g"][idx]
        h_p, h_r, h_g = fit["H_pos"][idx[:, :K]], fit["H_rot"][idx[:, :K]], fit["grip_G"][idx[:, :K]]
        h_w = h[idx[:, :K]]
        # Duration before q[0]; at j = 0 the rest start has H1[0] = q[0], so any value gives H2[-1] = q[0].
        h_prev = np.where(j > 0, h[np.maximum(j - 1, 0)], h_w[:, 0])
        rho = h_prev / h_w[:, 0]
        r0 = Rotation.from_matrix(q_r[:, 0])
        h2_r = (r0 * Rotation.from_rotvec(-rho[:, None] * (r0.inv() * Rotation.from_matrix(h_r[:, 0])).as_rotvec())).as_matrix()
        h2_p = q_p[:, 0] - rho[:, None] * (h_p[:, 0] - q_p[:, 0])
        h2_g = q_g[:, 0] - rho * (h_g[:, 0] - q_g[:, 0])
        tau_q = t_knot[idx] - t_now[:, None]
        tau_h = tau_q[:, :K] + h_w / 3.0
        pos, rot, grip, tau = np.zeros((n, T_P, 3)), np.zeros((n, T_P, 3, 3)), np.zeros((n, T_P)), np.zeros((n, T_P))
        pos[:, 0], rot[:, 0], grip[:, 0], tau[:, 0] = h2_p, h2_r, h2_g, tau_q[:, 0] - h_prev / 3.0
        pos[:, KNOTS], rot[:, KNOTS], grip[:, KNOTS], tau[:, KNOTS] = q_p, q_r, q_g, tau_q
        pos[:, HANDLES], rot[:, HANDLES], grip[:, HANDLES], tau[:, HANDLES] = h_p, h_r, h_g, tau_h
        out["obs"].append(o[np.stack([np.maximum(t - 1, 0), t], 1)])
        for k, v in (("pos", pos), ("rot", rot), ("grip", grip), ("tau", tau), ("demo", np.full(n, d)), ("t", t),
                     ("valid_mask", np.ones((n, T_P), bool))):
            out[k].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def load_local_windows(fits_dir, obs, demo_ids):
    """Read the pre-packed tau0 = 0 local windows of each demo, unnormalized.

    Args:
        fits_dir (Path): Directory of demo_<i>.hdf5 files from scripts/fit_local_windows.py or fit_local_windows_notail.py.
        obs (list): Per demo, observations (L, 53).
        demo_ids (list): Demo indices, same order as obs.

    Returns:
        dict: Same schema as make_windows.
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
    return {k: np.concatenate(v) for k, v in out.items()}


def load_windows(fits_dir, obs, demo_ids):
    """Load local windows if fits_dir holds demo_<i>.hdf5 files, else cut windows from the g0 fits.

    Args:
        fits_dir (Path): Fit directory.
        obs (list): Per demo, observations (L, 53).
        demo_ids (list): Demo indices, same order as obs.

    Returns:
        dict: Windows, schema of make_windows.
    """
    if (fits_dir / f"demo_{demo_ids[0]}.hdf5").exists():
        return load_local_windows(fits_dir, obs, demo_ids)
    return make_windows(obs, load_fits(fits_dir, demo_ids), demo_ids)


def fit_stats(obs, w):
    """Fit the scales over valid tokens: one global obs scale, the range of control positions, and per-token tau mean and std.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Windows from make_windows.

    Returns:
        NonUniformStats: Scales.
    """
    valid = w["valid_mask"]
    pos = w["pos"][valid]
    # Masked mean and std in the same operation order as np.mean / np.std, so an all-True mask gives the same bits.
    count = valid.sum(0)
    mean = np.where(valid, w["tau"], 0.0).sum(0) / count
    dev = w["tau"] - mean
    std = np.sqrt(np.where(valid, dev * dev, 0.0).sum(0) / count)
    # A constant token (tau(q[0]) = 0 in local windows) gets std 1, so its normalized value is 0, not NaN.
    return NonUniformStats(obs_scale=np.abs(np.concatenate(obs)).max(), pos_min=pos.min(0), pos_max=pos.max(0),
                           tau_mean=mean, tau_std=np.where(std < 1e-8, 1.0, std))


def normalize(w, stats):
    """Scale windows: obs by obs_scale, positions to [-1, 1], gripper unscaled, tau by its per-token z-score.

    Args:
        w (dict): Windows from make_windows.
        stats (NonUniformStats): Scales.

    Returns:
        dict: Same keys as w; obs, pos, rot, grip, tau float32.
    """
    lo, hi = np.asarray(stats.pos_min, np.float64), np.asarray(stats.pos_max, np.float64)
    out = dict(w)
    out["obs"] = (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)
    out["pos"] = (2.0 * (w["pos"] - lo) / (hi - lo) - 1.0).astype(np.float32)
    out["rot"] = w["rot"].astype(np.float32)
    out["grip"] = w["grip"].astype(np.float32)
    out["tau"] = ((w["tau"] - np.asarray(stats.tau_mean, np.float64)) / np.asarray(stats.tau_std, np.float64)).astype(np.float32)
    return out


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
