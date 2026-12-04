"""H45 segment RFM policy (docs/h45_architecture.md): world-frame knots, knot-relative handles (or world-frame handles
with handle_rfm), log-durations and gripper channel, one token per segment."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bezier_rfm.flow_matching import joint as jt
from bezier_rfm.flow_matching import spline
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.manifolds import pose

K = jt.K
TERMS = ("q_pos", "q_rot", "h_pos", "h_rot", "dur", "grip")
# H30 category shares (sum = 5): pose 2 (0.5 each for q/h pos/rot), timing 2, gripper 1.
LOSS_WEIGHTS = np.array([0.5, 0.5, 0.5, 0.5, 2.0, 1.0], dtype=np.float32)
EEF_POS = slice(44, 47)  # robot0_eef_pos in an observation (windows.OBS_KEYS)
# R_eef^T R_grip = R_z(-90 deg): grip-site rotation from the observed robot0_eef quaternion.
R_OFF = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
load_windows = jt.load_windows
durations = jt.durations


class State(NamedTuple):
    """Generated state: world knots q_1..q_K, handles, log-durations, gripper knots and handles.

    Without handle_rfm the handles are tangents d_k at q_k; with handle_rfm they are world poses H_k after the knots.
    """

    pos: jnp.ndarray  # (n, K, 3), or (n, 2K, 3) with handle_rfm: q_1..q_K then H_1..H_K
    rot: jnp.ndarray  # (n, K, 3, 3), or (n, 2K, 3, 3) with handle_rfm
    d: jnp.ndarray  # (n, K, 6): H_k = exp_{q_k}(d_k), world translation then q_k-body rotation vector; (n, K, 0) with handle_rfm
    y: jnp.ndarray  # (n, K): log h_1..h_K
    g: jnp.ndarray  # (n, K): g_1..g_K
    dG: jnp.ndarray  # (n, K): G_k - g_k


class Tangent(NamedTuple):
    """Flow velocity of a State: world translation and body rotation of the knots, then the Euclidean parts."""

    v: jnp.ndarray  # (n, K, 3), or (n, 2K, 3) with handle_rfm
    w: jnp.ndarray  # (n, K, 3), or (n, 2K, 3) with handle_rfm
    d: jnp.ndarray  # (n, K, 6), or (n, K, 0) with handle_rfm
    y: jnp.ndarray  # (n, K)
    g: jnp.ndarray  # (n, K)
    dG: jnp.ndarray  # (n, K)


class Cond(NamedTuple):
    """Conditioning inputs: normalized network inputs, the raw start state and the prior anchor."""

    obs: jnp.ndarray  # (n, 2, 55): 49 min-max channels, then the grip-site rot6d
    start: jnp.ndarray  # (n, 19)
    q0_pos: jnp.ndarray  # (n, 3)
    q0_rot: jnp.ndarray  # (n, 3, 3)
    v0: jnp.ndarray  # (n, 6): linear and grip-site body angular, physical units
    g0: jnp.ndarray  # (n,)
    gv0: jnp.ndarray  # (n,), 1/s
    a_pos: jnp.ndarray  # (n, 3): observed grip-site position of obs_0
    a_rot: jnp.ndarray  # (n, 3, 3): observed grip-site rotation of obs_0


class Stats(NamedTuple):
    """Prior, loss and input scales fitted on the training windows."""

    knot_pos: jnp.ndarray  # (2,): anchor->q_1, later steps
    knot_rot: jnp.ndarray  # (2,)
    handle_pos: jnp.ndarray  # ()
    handle_rot: jnp.ndarray  # ()
    q_pos_scale: jnp.ndarray  # (): RMS of q_k - anchor
    q_rot_scale: jnp.ndarray  # ()
    obs_min: jnp.ndarray  # (49,)
    obs_max: jnp.ndarray  # (49,)
    start_min: jnp.ndarray  # (3,): over all knots q_0..q_K
    start_max: jnp.ndarray  # (3,)
    v0_lin_rms: jnp.ndarray  # ()
    v0_ang_rms: jnp.ndarray  # (): world frame
    log_h_min: jnp.ndarray  # ()
    log_h_max: jnp.ndarray  # ()
    mu_h: jnp.ndarray  # ()
    sigma_h: jnp.ndarray  # ()
    s_g: jnp.ndarray  # (): RMS(g_k - g_0)
    s_big_g: jnp.ndarray  # (): RMS(G_k - g_k)
    gv0_rms: jnp.ndarray  # ()
    # Set only with handle_rfm, so the mode is part of the pytree structure (static under jit) and of stats.json.
    h_pos_scale: jnp.ndarray = None  # (): RMS of H_k - anchor
    h_rot_scale: jnp.ndarray = None  # ()


def _handle_rfm(stats):
    return stats.h_pos_scale is not None


def anchor(obs):
    """Return the observed grip-site pose of the latest observation frame.

    Args:
        obs (jnp.ndarray): Raw observations, shape (n, 2, 53).

    Returns:
        tuple: Positions, shape (n, 3), and rotations, shape (n, 3, 3).
    """
    return obs[:, -1, EEF_POS], ts.quat_to_rot(obs[:, -1, ts.QUAT]) @ R_OFF


def world_v0(q0_rot, v0):
    """Express start velocities in the world frame.

    Args:
        q0_rot (jnp.ndarray): Start rotations, shape (n, 3, 3).
        v0 (jnp.ndarray): Linear and grip-site body angular velocities, shape (n, 6).

    Returns:
        jnp.ndarray: Linear and world angular velocities, shape (n, 6).
    """
    return jnp.concatenate([v0[:, :3], (q0_rot @ v0[:, 3:, None])[..., 0]], -1)


def fit_stats(w, handle_rfm=False):
    """Fit all scales on training windows.

    Args:
        w (dict): Window arrays of load_windows.
        handle_rfm (bool): Also fit the world-frame handle scales, which selects the handle_rfm mode.

    Returns:
        Stats: Scales as float32 arrays.
    """
    qp, qr, hp, hr = w["q_pos"], w["q_rot"], w["H_pos"], w["H_rot"]
    a_pos, a_rot = (np.asarray(a, np.float64) for a in anchor(w["obs"]))
    v0w = np.asarray(world_v0(qr[:, 0], w["v0"]), np.float64)
    obs = ts._drop_quat(w["obs"].reshape(-1, w["obs"].shape[-1]))
    y, g, big_g = np.log(w["h"]), w["grip_g"], w["grip_G"]
    rms = lambda a: np.sqrt(np.mean(np.square(a)))
    s = Stats(
        knot_pos=np.array([spline._rms_pos(qp[:, 1] - a_pos), spline._rms_pos(qp[:, 2:] - qp[:, 1:-1])]),
        knot_rot=np.array([spline._rms_rot(spline._angle(a_rot, qr[:, 1])),
                           spline._rms_rot(spline._angle(qr[:, 1:-1], qr[:, 2:]))]),
        handle_pos=spline._rms_pos(hp[:, 1:] - qp[:, 1:]),
        handle_rot=spline._rms_rot(spline._angle(qr[:, 1:], hr[:, 1:])),
        q_pos_scale=spline._rms_pos(qp[:, 1:] - a_pos[:, None]),
        q_rot_scale=spline._rms_rot(spline._angle(a_rot[:, None], qr[:, 1:])),
        obs_min=obs.min(0), obs_max=obs.max(0),
        start_min=qp.reshape(-1, 3).min(0), start_max=qp.reshape(-1, 3).max(0),
        v0_lin_rms=spline._rms_pos(v0w[:, :3]), v0_ang_rms=spline._rms_pos(v0w[:, 3:]),
        log_h_min=y.min(), log_h_max=y.max(), mu_h=y.mean(), sigma_h=y.std(),
        s_g=rms(g[:, 1:] - g[:, :1]), s_big_g=rms(big_g[:, 1:] - g[:, 1:]), gv0_rms=rms(w["grip_v0"]),
    )
    if handle_rfm:
        s = s._replace(h_pos_scale=spline._rms_pos(hp[:, 1:] - a_pos[:, None]),
                       h_rot_scale=spline._rms_rot(spline._angle(a_rot[:, None], hr[:, 1:])))
    return Stats(*[None if a is None else jnp.asarray(a, jnp.float32) for a in s])


def start_token(q0_pos, q0_rot, v0w, g0, gv0, stats):
    """Build the normalized 19D start token.

    Args:
        q0_pos (jnp.ndarray): Start positions, shape (n, 3).
        q0_rot (jnp.ndarray): Start rotations, shape (n, 3, 3).
        v0w (jnp.ndarray): Linear and world angular start velocities, shape (n, 6).
        g0 (jnp.ndarray): Start gripper values, shape (n,).
        gv0 (jnp.ndarray): Start gripper slopes in 1/s, shape (n,).
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Start tokens, shape (n, 19).
    """
    lin, ang = v0w[:, :3] / stats.v0_lin_rms, v0w[:, 3:] / stats.v0_ang_rms
    norm = lambda a: jnp.linalg.norm(a, axis=-1, keepdims=True)
    return jnp.concatenate([ts._scale(q0_pos, stats.start_min, stats.start_max), ts.rot6d(q0_rot), lin, ang,
                            norm(lin), norm(ang), g0[:, None], (gv0 / stats.gv0_rms)[:, None]], -1)


def make_cond_from(obs, q0_pos, q0_rot, v0, g0, gv0, stats):
    """Build the conditioning inputs from raw observations and a start state.

    Args:
        obs (jnp.ndarray): Raw observations, shape (n, 2, 53).
        q0_pos (jnp.ndarray): Start positions, shape (n, 3).
        q0_rot (jnp.ndarray): Start rotations, shape (n, 3, 3).
        v0 (jnp.ndarray): Start velocities, linear and grip-site body angular, shape (n, 6).
        g0 (jnp.ndarray): Start gripper values, shape (n,).
        gv0 (jnp.ndarray): Start gripper slopes in 1/s, shape (n,).
        stats (Stats): Scales.

    Returns:
        Cond: Conditioning inputs.
    """
    obs_n = jnp.concatenate([ts._scale(ts._drop_quat(obs), stats.obs_min, stats.obs_max),
                             ts.rot6d(ts.quat_to_rot(obs[..., ts.QUAT]) @ R_OFF)], -1)
    start = start_token(q0_pos, q0_rot, world_v0(q0_rot, v0), g0, gv0, stats)
    return Cond(obs_n, start, q0_pos, q0_rot, v0, g0, gv0, *anchor(obs))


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


def jitter_cond(key, cond, stats, pos_std, rot_std, vel_std):
    """Perturb the start pose and velocity seen by the start token; targets, prior and raw start state stay exact.

    Args:
        key (jax.Array): PRNG key.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.
        pos_std (float): q_0 translation std per axis in m.
        rot_std (float): q_0 rotation std per axis in rad.
        vel_std (float): v_0 std per axis, relative to v0_lin_rms and v0_ang_rms.

    Returns:
        Cond: Conditioning inputs with a perturbed start token.
    """
    kp, kr, kv = jax.random.split(key, 3)
    n = cond.q0_pos.shape[0]
    q0_pos, q0_rot = pose.exp(cond.q0_pos, cond.q0_rot, pos_std * jax.random.normal(kp, (n, 3)),
                              rot_std * jax.random.normal(kr, (n, 3)))
    v_scale = jnp.concatenate([jnp.full(3, stats.v0_lin_rms), jnp.full(3, stats.v0_ang_rms)])
    v0w = world_v0(cond.q0_rot, cond.v0) + vel_std * v_scale * jax.random.normal(kv, (n, 6))
    return cond._replace(start=start_token(q0_pos, q0_rot, v0w, cond.g0, cond.gv0, stats))


def target_state(w, dtype=jnp.float32, handle_rfm=False):
    """Build the targets of windows.

    Args:
        w (dict): Window arrays of load_windows.
        dtype (jnp.dtype): Output dtype; float64 needs jax.enable_x64.
        handle_rfm (bool): Handles as world poses after the knots instead of knot tangents.

    Returns:
        State: Targets.
    """
    f = lambda a: jnp.asarray(a, dtype)
    qp, qr = w["q_pos"][:, 1:], w["q_rot"][:, 1:]
    if handle_rfm:
        qp, qr = np.concatenate([qp, w["H_pos"][:, 1:]], 1), np.concatenate([qr, w["H_rot"][:, 1:]], 1)
        d = np.zeros(qp.shape[:1] + (K, 0))
    else:
        d = jnp.concatenate(pose.log(qp, qr, w["H_pos"][:, 1:], w["H_rot"][:, 1:]), -1)
    return State(f(qp), f(qr), f(d), f(np.log(w["h"])), f(w["grip_g"][:, 1:]),
                 f(w["grip_G"][:, 1:] - w["grip_g"][:, 1:]))


def to_joint(x):
    """Decode states to the joint-policy layout: H_k = exp_{q_k}(d_k) (as is with handle_rfm), G_k = g_k + dG_k.

    Args:
        x (State): States.

    Returns:
        jt.State: Poses q_1..q_K then H_1..H_K, log-durations, gripper knots and handles.
    """
    if x.pos.shape[1] == 2 * K:
        return jt.State(x.pos, x.rot, x.y, x.g, x.g + x.dG)
    hp, hr = pose.exp(x.pos, x.rot, x.d[..., :3], x.d[..., 3:])
    return jt.State(jnp.concatenate([x.pos, hp], 1), jnp.concatenate([x.rot, hr], 1), x.y, x.g, x.g + x.dG)


def _d_scale(stats):
    return jnp.concatenate([jnp.full(3, stats.handle_pos), jnp.full(3, stats.handle_rot)])


def sample_prior(key, cond, stats):
    """Draw prior states: random-walk knots from the observed anchor, handles around them, log h and gripper channel.

    Args:
        key (jax.Array): PRNG key.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        State: Prior samples.
    """
    kp, kd, ky, kg, kb = jax.random.split(key, 5)
    # ts.sample_prior also draws handles H_0 = exp_{q_0}(handle scales * N(0, I)); handle_rfm keeps them as the
    # coupled handle prior, otherwise only its K knots are used.
    p = ts.sample_prior(kp, cond.a_pos, cond.a_rot, stats)
    n = cond.g0.shape[0]
    if _handle_rfm(stats):
        pos, rot, d = p.pos, p.rot, jnp.zeros((n, K, 0))
    else:
        pos, rot, d = p.pos[:, :K], p.rot[:, :K], _d_scale(stats) * jax.random.normal(kd, (n, K, 6))
    y = stats.mu_h + stats.sigma_h * jax.random.normal(ky, (n, K))
    g = cond.g0[:, None] + stats.s_g * jax.random.normal(kg, (n, K))
    return State(pos, rot, d, y, g, stats.s_big_g * jax.random.normal(kb, (n, K)))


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
    dd, dy, dg, db = x1.d - x0.d, x1.y - x0.y, x1.g - x0.g, x1.dG - x0.dG
    tc = t[:, None]
    xt = State(p.pos, p.rot, x0.d + tc[..., None] * dd, x0.y + tc * dy, x0.g + tc * dg, x0.dG + tc * db)
    return xt, Tangent(u.v, u.w, dd, dy, dg, db)


def features(x, stats):
    """Build the segment-token inputs and the duration inputs of the FiLM condition.

    Args:
        x (State): Current states.
        stats (Stats): Scales.

    Returns:
        tuple: Segment features (n, K, 19), or (n, K, 22) with handle_rfm, normalized log h (n, K) and its backward
            difference (n, K).
    """
    y_n = (x.y - stats.mu_h) / stats.sigma_h
    # y_0 := y_1, so dy_1 = 0 and segment k never sees y_{k+1}.
    dy = y_n - jnp.concatenate([y_n[:, :1], y_n[:, :-1]], 1)
    pose_f = lambda p, r: [ts._scale(p, stats.start_min, stats.start_max), ts.rot6d(r)]
    handle = pose_f(x.pos[:, K:], x.rot[:, K:]) if _handle_rfm(stats) else [x.d / _d_scale(stats)]
    seg = jnp.concatenate(pose_f(x.pos[:, :K], x.rot[:, :K]) + handle +
                          [x.g[..., None], (x.dG / stats.s_big_g)[..., None], y_n[..., None], dy[..., None]], -1)
    return seg, y_n, dy


def velocity(model, x, t, cond, stats):
    """Evaluate the flow velocity in physical units.

    Args:
        model (callable): SegmentRFM, model(seg (n,K,19), y_n, dy (n,K), obs, start, t) -> (n, K, 15).
        x (State): Current states.
        t (jnp.ndarray): Flow times, shape (n,).
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        Tangent: Velocities, omega in each pose's body frame.
    """
    seg, y_n, dy = features(x, stats)
    out = model(seg, y_n, dy, cond.obs, cond.start, t)
    v, w = out[..., :3] * stats.q_pos_scale, out[..., 3:6] * stats.q_rot_scale
    if _handle_rfm(stats):
        # Columns 6:12 are the world velocity of H_k, appended after the knots.
        v = jnp.concatenate([v, out[..., 6:9] * stats.h_pos_scale], 1)
        w = jnp.concatenate([w, out[..., 9:12] * stats.h_rot_scale], 1)
        d = out[..., 6:6]
    else:
        d = out[..., 6:12] * _d_scale(stats)
    # The network predicts world omega; omega_body = R_t^T omega_world.
    w = (jnp.swapaxes(x.rot, -1, -2) @ w[..., None])[..., 0]
    return Tangent(v, w, d, out[..., 12] * stats.sigma_h, out[..., 13] * stats.s_g, out[..., 14] * stats.s_big_g)


def loss(model, x0, x1, t, cond, stats):
    """Compute the per-sample loss terms of TERMS.

    Args:
        model (callable): SegmentRFM.
        x0 (State): Prior states.
        x1 (State): Target states.
        t (jnp.ndarray): Flow times, shape (n,).
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Terms q_pos, q_rot, h_pos, h_rot, dur, grip, shape (n, 6); the loss is their sum.
    """
    xt, u = path(x0, x1, t)
    pred = velocity(model, xt, t, cond, stats)
    ms = lambda a, b, s: jnp.mean((((a - b) / s) ** 2).reshape(a.shape[0], -1), -1)
    grip = 0.5 * (ms(pred.g, u.g, stats.s_g) + ms(pred.dG, u.dG, stats.s_big_g))
    if _handle_rfm(stats):
        h = [ms(pred.v[:, K:], u.v[:, K:], stats.h_pos_scale), ms(pred.w[:, K:], u.w[:, K:], stats.h_rot_scale)]
    else:
        h = [ms(pred.d[..., :3], u.d[..., :3], stats.handle_pos), ms(pred.d[..., 3:], u.d[..., 3:], stats.handle_rot)]
    return jnp.stack([ms(pred.v[:, :K], u.v[:, :K], stats.q_pos_scale), ms(pred.w[:, :K], u.w[:, :K], stats.q_rot_scale),
                      *h, ms(pred.y, u.y, stats.sigma_h), grip], -1)


def sample(model, x0, cond, stats, n_steps):
    """Integrate the flow from t = 0 to 1 with exp-Euler pose steps, rotation projection and Euler steps elsewhere.

    Args:
        model (callable): SegmentRFM.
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
        return State(pos, pose.project_rot(rot), x.d + dt * u.d, x.y + dt * u.y, x.g + dt * u.g, x.dG + dt * u.dG), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(n_steps))
    return x1
