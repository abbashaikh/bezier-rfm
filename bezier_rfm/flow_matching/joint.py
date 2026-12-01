"""Joint RFM policy (plan.md 12): one flow over the 2K poses, the K log-durations and the spline gripper channel."""

from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.fitting.gripper import window_end_handle
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.manifolds import pose

K = ts.K
TERMS = ("pos", "rot", "dur", "grip")
GRIP_KEYS = ("grip_g", "grip_G", "grip_v0")


class State(NamedTuple):
    """Generated joint state: poses q_1..q_K then H_1..H_K, log-durations, gripper knots and handles."""

    pos: jnp.ndarray  # (n, 2K, 3)
    rot: jnp.ndarray  # (n, 2K, 3, 3)
    y: jnp.ndarray  # (n, K): log h_1..h_K
    g: jnp.ndarray  # (n, K): g_1..g_K
    big_g: jnp.ndarray  # (n, K): G_1..G_K


class Tangent(NamedTuple):
    """Flow velocity of a State: world translation, body rotation, then the Euclidean parts."""

    v: jnp.ndarray  # (n, 2K, 3)
    w: jnp.ndarray  # (n, 2K, 3)
    y: jnp.ndarray  # (n, K)
    g: jnp.ndarray  # (n, K)
    big_g: jnp.ndarray  # (n, K)


class Cond(NamedTuple):
    """Conditioning inputs: normalized network inputs and the raw start state."""

    obs: jnp.ndarray  # (n, 2, 55)
    start: jnp.ndarray  # (n, 15)
    start_grip: jnp.ndarray  # (n, 2): g_0, gv0 / gv0_rms
    q0_pos: jnp.ndarray  # (n, 3)
    q0_rot: jnp.ndarray  # (n, 3, 3)
    v0: jnp.ndarray  # (n, 6), physical units
    g0: jnp.ndarray  # (n,)
    gv0: jnp.ndarray  # (n,), 1/s


class Stats(NamedTuple):
    """Two-stage scales plus the log-duration and gripper scales, fitted on the training windows."""

    knot_pos: jnp.ndarray
    knot_rot: jnp.ndarray
    handle_pos: jnp.ndarray
    handle_rot: jnp.ndarray
    pos_scale: jnp.ndarray
    rot_scale: jnp.ndarray
    obs_lo: jnp.ndarray
    obs_hi: jnp.ndarray
    start_lo: jnp.ndarray
    start_hi: jnp.ndarray
    v0_lin: jnp.ndarray
    v0_ang: jnp.ndarray
    log_h_min: jnp.ndarray
    log_h_max: jnp.ndarray
    log_T_min: jnp.ndarray
    log_T_max: jnp.ndarray
    mu_h: jnp.ndarray  # (): mean of log h
    sigma_h: jnp.ndarray  # (): std of log h
    s_g: jnp.ndarray  # (): RMS(g_k - g_0), prior of the gripper knots
    s_big_g: jnp.ndarray  # (): RMS(G_k - g_k), prior of the gripper handles
    s_gp: jnp.ndarray  # (): RMS of g_k - g_0 and G_k - g_0, loss scale
    gv0_rms: jnp.ndarray  # ()


def load_windows(path):
    """Read the windows of a joint window file, with the last gripper handle rescaled for rho = 1 at the window end.

    Args:
        path (str): Window HDF5 file with windows/grip_g, grip_G, grip_v0 (scripts/add_gripper_channel.py).

    Returns:
        dict: wl.KEYS arrays plus grip_g (N, K+1), grip_G (N, K+1), grip_v0 (N,).
    """
    w = wl.load_windows(path)
    with h5py.File(path, "r") as f:
        w.update({k: f["windows"][k][()] for k in GRIP_KEYS})
        # add_gripper_channel.py stores the fit's forward handle at the window end; cut_windows rescales H_K there.
        h_after = np.empty(len(w["demo"]))
        for stem, group in f["fits"].items():
            name, grid = stem.rsplit("_g", 1)
            sel = np.flatnonzero((w["demo"] == int(name.split("_")[1])) & (w["grid"] == int(grid)))
            h_fit = group["h"][:]
            # After the last fit segment, cut_windows repeats its duration.
            h_after[sel] = np.r_[h_fit, h_fit[-1]][w["knot"][sel] + K]
    w["grip_G"] = w["grip_G"].copy()
    w["grip_G"][:, K] = window_end_handle(w["grip_g"][:, K], w["grip_G"][:, K], w["h"][:, -1], h_after)
    return w


def fit_stats(w):
    """Fit all scales on training windows.

    Args:
        w (dict): Window arrays of load_windows.

    Returns:
        Stats: Scales as float32 arrays.
    """
    s = ts.fit_stats(w)
    y, g, big_g = np.log(w["h"]), w["grip_g"], w["grip_G"]
    rms = lambda a: np.sqrt(np.mean(np.square(a)))
    dg, dbig = g[:, 1:] - g[:, :1], big_g[:, 1:] - g[:, :1]
    extra = (y.mean(), y.std(), rms(dg), rms(big_g[:, 1:] - g[:, 1:]), rms(np.concatenate([dg, dbig], 1)),
             rms(w["grip_v0"]))
    return Stats(*s, *[jnp.asarray(a, jnp.float32) for a in extra])


def make_cond_from(obs, q0_pos, q0_rot, v0, g0, gv0, stats):
    """Build the conditioning inputs from raw observations and a start state.

    Args:
        obs (jnp.ndarray): Raw observations, shape (n, 2, 53).
        q0_pos (jnp.ndarray): Start positions, shape (n, 3).
        q0_rot (jnp.ndarray): Start rotations, shape (n, 3, 3).
        v0 (jnp.ndarray): Start velocities, linear and body angular, shape (n, 6).
        g0 (jnp.ndarray): Start gripper values, shape (n,).
        gv0 (jnp.ndarray): Start gripper slopes in 1/s, shape (n,).
        stats (Stats): Scales.

    Returns:
        Cond: Conditioning inputs.
    """
    c = ts.make_cond_from(obs, q0_pos, q0_rot, v0, stats)
    return Cond(c.obs, c.start, jnp.stack([g0, gv0 / stats.gv0_rms], -1), c.q0_pos, c.q0_rot, c.v0, g0, gv0)


def make_cond(w, stats):
    """Build the conditioning inputs of windows.

    Args:
        w (dict): Window arrays of load_windows.
        stats (Stats): Scales.

    Returns:
        Cond: Conditioning inputs, float32.
    """
    f = lambda a: jnp.asarray(a, jnp.float32)
    return make_cond_from(f(w["obs"]), f(w["q_pos"][:, 0]), f(w["q_rot"][:, 0]), f(w["v0"]), f(w["grip_g"][:, 0]),
                          f(w["grip_v0"]), stats)


def target_state(w):
    """Build the targets of windows.

    Args:
        w (dict): Window arrays of load_windows.

    Returns:
        State: Targets, float32.
    """
    p = ts.target_poses(w)
    f = lambda a: jnp.asarray(a, jnp.float32)
    return State(p.pos, p.rot, f(np.log(w["h"])), f(w["grip_g"][:, 1:]), f(w["grip_G"][:, 1:]))


def sample_prior(key, cond, stats):
    """Draw prior states: two-stage pose prior, Gaussian log h, gripper knots around g_0 and handles around their knots.

    Args:
        key (jax.Array): PRNG key.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        State: Prior samples.
    """
    kp, ky, kg, kb = jax.random.split(key, 4)
    p = ts.sample_prior(kp, cond.q0_pos, cond.q0_rot, stats)
    n = cond.g0.shape[0]
    y = stats.mu_h + stats.sigma_h * jax.random.normal(ky, (n, K))
    g = cond.g0[:, None] + stats.s_g * jax.random.normal(kg, (n, K))
    return State(p.pos, p.rot, y, g, g + stats.s_big_g * jax.random.normal(kb, (n, K)))


def path(x0, x1, t):
    """Return the point x_t on the path from x0 to x1 (geodesic poses, straight Euclidean parts) and its velocity.

    Args:
        x0 (State): Prior states.
        x1 (State): Target states.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).

    Returns:
        tuple: x_t (State) and the target velocity (Tangent).
    """
    p, u = ts.geodesic(ts.PoseState(x0.pos, x0.rot), ts.PoseState(x1.pos, x1.rot), t)
    dy, dg, db = x1.y - x0.y, x1.g - x0.g, x1.big_g - x0.big_g
    tc = t[:, None]
    return State(p.pos, p.rot, x0.y + tc * dy, x0.g + tc * dg, x0.big_g + tc * db), Tangent(u.v, u.w, dy, dg, db)


def velocity(model, x, t, cond, stats):
    """Evaluate the joint flow velocity in physical units.

    Args:
        model (callable): JointRFM, model(poses, y_n, g, big_g, obs, start, start_grip, t) -> (poses (n,2K,6), y, g, big_g (n,K)).
        x (State): Current states.
        t (jnp.ndarray): Flow times, shape (n,).
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        Tangent: Velocities, omega in each pose's body frame.
    """
    poses = ts.features(ts.PoseState(x.pos, x.rot), cond, stats)
    out, oy, og, ob = model(poses, (x.y - stats.mu_h) / stats.sigma_h, x.g, x.big_g, cond.obs, cond.start,
                            cond.start_grip, t)
    v, w = out[..., :3] * stats.pos_scale, out[..., 3:] * stats.rot_scale
    # The network predicts start-frame omega; omega_body = R_t^T R_s omega_start.
    w = (jnp.swapaxes(x.rot, -1, -2) @ cond.q0_rot[:, None] @ w[..., None])[..., 0]
    return Tangent(v, w, oy * stats.sigma_h, og * stats.s_gp, ob * stats.s_gp)


def loss(model, x0, x1, t, cond, stats):
    """Compute the per-sample loss terms pos, rot, dur and grip.

    Args:
        model (callable): JointRFM.
        x0 (State): Prior states.
        x1 (State): Target states.
        t (jnp.ndarray): Flow times, shape (n,).
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Terms pos, rot, dur, grip, shape (n, 4); the loss is their sum.
    """
    xt, u = path(x0, x1, t)
    pred = velocity(model, xt, t, cond, stats)
    ms = lambda a, b, s: jnp.mean((((a - b) / s) ** 2).reshape(a.shape[0], -1), -1)
    grip = 0.5 * (ms(pred.g, u.g, stats.s_gp) + ms(pred.big_g, u.big_g, stats.s_gp))
    return jnp.stack([ms(pred.v, u.v, stats.pos_scale), ms(pred.w, u.w, stats.rot_scale),
                      ms(pred.y, u.y, stats.sigma_h), grip], -1)


def sample(model, x0, cond, stats, n_steps):
    """Integrate the joint flow from t = 0 to 1 with exp-Euler steps and rotation projection.

    Args:
        model (callable): JointRFM.
        x0 (State): Prior states.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.
        n_steps (int): Number of Euler steps.

    Returns:
        State: Samples at t = 1.
    """
    dt = 1.0 / n_steps

    def step(x, k):
        u = velocity(model, x, jnp.full(x.y.shape[:1], k * dt), cond, stats)
        pos, rot = pose.exp(x.pos, x.rot, dt * u.v, dt * u.w)
        # Projection removes float32 drift off SO(3) (H12.1).
        return State(pos, pose.project_rot(rot), x.y + dt * u.y, x.g + dt * u.g, x.big_g + dt * u.big_g), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(n_steps))
    return x1


def durations(x, stats):
    """Return the segment durations of samples, with log h clipped to the training range.

    Args:
        x (State): Samples.
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Durations in s, shape (n, K).
    """
    return jnp.exp(jnp.clip(x.y, stats.log_h_min, stats.log_h_max))


def executor_window(x, h, i):
    """Pack one sample as a JointExecutor window: z = log T and logits = log h give back h exactly.

    Args:
        x (State): Samples.
        h (jnp.ndarray): Durations in s, shape (n, K).
        i (int): Sample index.

    Returns:
        dict: q_pos (K+1,3), q_rot, H_pos, H_rot (index 0 is ignored), z (), logits (K,), grip_g (K,), grip_G (K,).
    """
    pos, rot, hi = np.asarray(x.pos[i], float), np.asarray(x.rot[i], float), np.asarray(h[i], float)
    pad = lambda a: np.concatenate([np.zeros_like(a[:1]), a])
    return {"q_pos": pad(pos[:K]), "q_rot": pad(rot[:K]), "H_pos": pad(pos[K:]), "H_rot": pad(rot[K:]),
            "z": np.log(hi.sum()), "logits": np.log(hi), "grip_g": np.asarray(x.g[i], float),
            "grip_G": np.asarray(x.big_g[i], float)}
