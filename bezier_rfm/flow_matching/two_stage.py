"""Two-stage policy (plan.md 11): Stage 1 RFM on the 2K poses, Stage 2 two-hot durations and BCE gripper given the poses."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from bezier_rfm.flow_matching import spline
from bezier_rfm.manifolds import pose

K = 3
N_GRIP = 12
N_BINS = 256
TERMS1 = ("pos", "rot")
TERMS2 = ("dur", "grip", "log_T")
WEIGHTS2 = (1.0, 1.0, 0.1)
QUAT = slice(47, 51)  # robot0_eef_quat (x, y, z, w) in an observation (windows.OBS_KEYS)


class PoseState(NamedTuple):
    """Generated poses: q_1..q_K then H_1..H_K."""

    pos: jnp.ndarray  # (n, 2K, 3)
    rot: jnp.ndarray  # (n, 2K, 3, 3)


class PoseTangent(NamedTuple):
    """Flow velocity of a PoseState: world translation and body rotation."""

    v: jnp.ndarray  # (n, 2K, 3)
    w: jnp.ndarray  # (n, 2K, 3)


class Cond(NamedTuple):
    """Conditioning inputs: normalized network inputs and the raw start state."""

    obs: jnp.ndarray  # (n, 2, 55): 49 percentile-scaled channels, then the 6D eef rotation
    start: jnp.ndarray  # (n, 15)
    q0_pos: jnp.ndarray  # (n, 3)
    q0_rot: jnp.ndarray  # (n, 3, 3)
    v0: jnp.ndarray  # (n, 6), physical units


class Timing(NamedTuple):
    """Stage 2 targets."""

    log_h: jnp.ndarray  # (n, K)
    log_T: jnp.ndarray  # (n,)
    grip: jnp.ndarray  # (n, N_GRIP), in {0, 1}


class Stats(NamedTuple):
    """Prior, loss, input and bin scales fitted on the training windows."""

    knot_pos: jnp.ndarray  # (2,): q0->q1, later steps
    knot_rot: jnp.ndarray  # (2,)
    handle_pos: jnp.ndarray  # ()
    handle_rot: jnp.ndarray  # ()
    pos_scale: jnp.ndarray  # (): pooled offset from q_0
    rot_scale: jnp.ndarray  # ()
    obs_lo: jnp.ndarray  # (49,): 1st percentile of the non-quat channels
    obs_hi: jnp.ndarray  # (49,): 99th percentile
    start_lo: jnp.ndarray  # (3,)
    start_hi: jnp.ndarray  # (3,)
    v0_lin: jnp.ndarray  # ()
    v0_ang: jnp.ndarray  # ()
    log_h_min: jnp.ndarray  # ()
    log_h_max: jnp.ndarray  # ()
    log_T_min: jnp.ndarray  # ()
    log_T_max: jnp.ndarray  # ()


def fit_stats(w):
    """Fit all scales on training windows.

    Args:
        w (dict): Window arrays q_pos, q_rot, H_pos, H_rot, h (N,K), logits, z, v0 (N,6), obs (N,2,D).

    Returns:
        Stats: Scales as float32 arrays.
    """
    s = spline.fit_stats(w)
    obs = _drop_quat(w["obs"].reshape(-1, w["obs"].shape[-1]))
    log_h, log_T = np.log(w["h"]), np.log(w["h"].sum(-1))
    out = Stats(
        s.knot_pos, s.knot_rot, s.handle_pos, s.handle_rot, s.pos_scale, s.rot_scale,
        *np.percentile(obs, [1, 99], axis=0),
        *np.percentile(w["q_pos"][:, 0], [1, 99], axis=0),
        s.v0_lin, s.v0_ang,
        log_h.min(), log_h.max(), log_T.min(), log_T.max(),
    )
    return Stats(*[jnp.asarray(a, jnp.float32) for a in out])


def _drop_quat(obs):
    return np.concatenate([obs[..., :QUAT.start], obs[..., QUAT.stop:]], -1) if isinstance(obs, np.ndarray) else \
        jnp.concatenate([obs[..., :QUAT.start], obs[..., QUAT.stop:]], -1)


def _scale(x, lo, hi):
    # Affine map lo -> -1, hi -> 1, no clip.
    return 2.0 * (x - lo) / jnp.maximum(hi - lo, 1e-6) - 1.0


def quat_to_rot(q):
    """Map unit quaternions (x, y, z, w) to rotation matrices.

    Args:
        q (jnp.ndarray): Quaternions, shape (..., 4).

    Returns:
        jnp.ndarray: Rotation matrices, shape (..., 3, 3).
    """
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return jnp.stack([jnp.stack(r, -1) for r in rows], -2)


def rot6d(r):
    """Return the first two columns of rotation matrices.

    Args:
        r (jnp.ndarray): Rotations, shape (..., 3, 3).

    Returns:
        jnp.ndarray: Columns 0 then 1, shape (..., 6).
    """
    return jnp.concatenate([r[..., :, 0], r[..., :, 1]], -1)


def make_cond_from(obs, q0_pos, q0_rot, v0, stats):
    """Build the conditioning inputs from raw observations and a start state.

    Args:
        obs (jnp.ndarray): Raw observations, shape (n, 2, 53).
        q0_pos (jnp.ndarray): Start positions, shape (n, 3).
        q0_rot (jnp.ndarray): Start rotations, shape (n, 3, 3).
        v0 (jnp.ndarray): Start velocities, linear and body angular, shape (n, 6).
        stats (Stats): Scales.

    Returns:
        Cond: Conditioning inputs.
    """
    obs_n = jnp.concatenate([_scale(_drop_quat(obs), stats.obs_lo, stats.obs_hi), rot6d(quat_to_rot(obs[..., QUAT]))], -1)
    start = jnp.concatenate([_scale(q0_pos, stats.start_lo, stats.start_hi), rot6d(q0_rot),
                             v0[:, :3] / stats.v0_lin, v0[:, 3:] / stats.v0_ang], -1)
    return Cond(obs_n, start, q0_pos, q0_rot, v0)


def make_cond(w, stats):
    """Build the conditioning inputs of windows.

    Args:
        w (dict): Window arrays q_pos (n,K+1,3), q_rot (n,K+1,3,3), v0 (n,6), obs (n,2,53).
        stats (Stats): Scales.

    Returns:
        Cond: Conditioning inputs, float32.
    """
    f = lambda a: jnp.asarray(a, jnp.float32)
    return make_cond_from(f(w["obs"]), f(w["q_pos"][:, 0]), f(w["q_rot"][:, 0]), f(w["v0"]), stats)


def target_poses(w):
    """Build the Stage 1 targets of windows.

    Args:
        w (dict): Window arrays q_pos, q_rot, H_pos, H_rot.

    Returns:
        PoseState: Targets, float32.
    """
    f = lambda a: jnp.asarray(a, jnp.float32)
    return PoseState(f(np.concatenate([w["q_pos"][:, 1:], w["H_pos"][:, 1:]], 1)),
                     f(np.concatenate([w["q_rot"][:, 1:], w["H_rot"][:, 1:]], 1)))


def target_timing(w):
    """Build the Stage 2 targets of windows.

    Args:
        w (dict): Window arrays h (n,K) and gripper (n,N_GRIP) in {-1, 1}.

    Returns:
        Timing: Targets, float32.
    """
    f = lambda a: jnp.asarray(a, jnp.float32)
    return Timing(f(np.log(w["h"])), f(np.log(w["h"].sum(-1))), f((w["gripper"] + 1.0) / 2.0))


def jitter_poses(key, x, pos_std, rot_std):
    """Perturb poses with Gaussian world-frame translations and body-frame rotation vectors.

    Args:
        key (jax.Array): PRNG key.
        x (PoseState): Poses, pos (n, 2K, 3) and rot (n, 2K, 3, 3).
        pos_std (float): Translation std per axis in m.
        rot_std (float): Rotation std per axis in rad.

    Returns:
        PoseState: Perturbed poses, rotations on SO(3).
    """
    kp, kr = jax.random.split(key)
    dp = pos_std * jax.random.normal(kp, x.pos.shape)
    dw = rot_std * jax.random.normal(kr, x.pos.shape)
    return PoseState(*pose.exp(x.pos, x.rot, dp, dw))


# ---- Stage 1: RFM on the poses

def sample_prior(key, q0_pos, q0_rot, stats):
    """Draw prior poses: random-walk knots from q_0 and perturbed handles.

    Args:
        key (jax.Array): PRNG key.
        q0_pos (jnp.ndarray): Start positions, shape (n, 3).
        q0_rot (jnp.ndarray): Start rotations, shape (n, 3, 3).
        stats (Stats): Scales.

    Returns:
        PoseState: Prior samples.
    """
    n = q0_pos.shape[0]
    kq, kh = jax.random.split(key)
    eq, eh = jax.random.normal(kq, (n, K, 6)), jax.random.normal(kh, (n, K, 6))
    # Step 0 uses the first scale pair, steps 1..K-1 share the second.
    sp = jnp.concatenate([stats.knot_pos[:1], jnp.repeat(stats.knot_pos[1:], K - 1)])
    sr = jnp.concatenate([stats.knot_rot[:1], jnp.repeat(stats.knot_rot[1:], K - 1)])
    p, r, qp, qr = q0_pos, q0_rot, [], []
    for k in range(K):
        p, r = pose.exp(p, r, sp[k] * eq[:, k, :3], sr[k] * eq[:, k, 3:])
        qp.append(p)
        qr.append(r)
    qp, qr = jnp.stack(qp, 1), jnp.stack(qr, 1)
    hp, hr = pose.exp(qp, qr, stats.handle_pos * eh[..., :3], stats.handle_rot * eh[..., 3:])
    return PoseState(jnp.concatenate([qp, hp], 1), jnp.concatenate([qr, hr], 1))


def geodesic(x0, x1, t):
    """Return the point x_t on the geodesic from x0 to x1 and its constant velocity log_{x0}(x1).

    Args:
        x0 (PoseState): Prior poses.
        x1 (PoseState): Target poses.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).

    Returns:
        tuple: x_t (PoseState) and the target velocity (PoseTangent).
    """
    v, w = pose.log(x0.pos, x0.rot, x1.pos, x1.rot)
    tp = t[:, None, None]
    return PoseState(*pose.exp(x0.pos, x0.rot, tp * v, tp * w)), PoseTangent(v, w)


def features(x, cond, stats):
    """Build the pose-token inputs: offset from q_0 and start-frame rotation, both scaled.

    Args:
        x (PoseState): Poses.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Pose features, q_1..q_K then H_1..H_K, shape (n, 2K, 12).
    """
    n = x.pos.shape[0]
    dp = (x.pos - cond.q0_pos[:, None]) / stats.pos_scale
    rot = (jnp.swapaxes(cond.q0_rot, -1, -2)[:, None] @ x.rot - jnp.eye(3)) / stats.rot_scale
    return jnp.concatenate([dp, rot.reshape(n, 2 * K, 9)], -1)


def velocity(model, x, t, cond, stats):
    """Evaluate the Stage 1 flow velocity in physical units.

    Args:
        model (callable): PoseRFM, model(poses (n,2K,12), obs, start, t) -> (n, 2K, 6).
        x (PoseState): Current poses.
        t (jnp.ndarray): Flow times, shape (n,).
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        PoseTangent: Velocities, omega in each pose's body frame.
    """
    out = model(features(x, cond, stats), cond.obs, cond.start, t)
    v, w = out[..., :3] * stats.pos_scale, out[..., 3:] * stats.rot_scale
    # The network predicts start-frame omega; omega_body = R_t^T R_s omega_start.
    w = (jnp.swapaxes(x.rot, -1, -2) @ cond.q0_rot[:, None] @ w[..., None])[..., 0]
    return PoseTangent(v, w)


def loss1(model, x0, x1, t, cond, stats):
    """Compute the per-sample Stage 1 RFM loss terms pos and rot.

    Args:
        model (callable): PoseRFM.
        x0 (PoseState): Prior poses.
        x1 (PoseState): Target poses.
        t (jnp.ndarray): Flow times, shape (n,).
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Terms pos, rot, shape (n, 2); the loss is their sum.
    """
    xt, u = geodesic(x0, x1, t)
    pred = velocity(model, xt, t, cond, stats)
    ms = lambda a, b, s: jnp.mean((((a - b) / s) ** 2).reshape(a.shape[0], -1), -1)
    return jnp.stack([ms(pred.v, u.v, stats.pos_scale), ms(pred.w, u.w, stats.rot_scale)], -1)


def sample(model, x0, cond, stats, n_steps):
    """Integrate the Stage 1 flow from t = 0 to 1 with exp-Euler steps and rotation projection.

    Args:
        model (callable): PoseRFM.
        x0 (PoseState): Prior poses.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.
        n_steps (int): Number of Euler steps.

    Returns:
        PoseState: Samples at t = 1.
    """
    dt = 1.0 / n_steps

    def step(x, k):
        u = velocity(model, x, jnp.full(x.pos.shape[:1], k * dt), cond, stats)
        pos, rot = pose.exp(x.pos, x.rot, dt * u.v, dt * u.w)
        # Projection removes float32 drift off SO(3) (H12.1).
        return PoseState(pos, pose.project_rot(rot)), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(n_steps))
    return x1


# ---- Stage 2: two-hot durations and BCE gripper

def bin_centers(lo, hi, n=N_BINS):
    """Return evenly spaced bin centers from lo to hi.

    Args:
        lo (float): First center.
        hi (float): Last center.
        n (int): Number of bins.

    Returns:
        jnp.ndarray: Centers, shape (n,).
    """
    return jnp.linspace(lo, hi, n)


def two_hot(y, lo, hi, n=N_BINS):
    """Encode values as two-hot weights on the two nearest bin centers, clipped to [lo, hi].

    Args:
        y (jnp.ndarray): Values, shape (...).
        lo (float): First center.
        hi (float): Last center.
        n (int): Number of bins.

    Returns:
        jnp.ndarray: Weights, shape (..., n).
    """
    x = (jnp.clip(y, lo, hi) - lo) / ((hi - lo) / (n - 1))
    i = jnp.clip(jnp.floor(x), 0, n - 2).astype(jnp.int32)
    a = (x - i)[..., None]
    return jax.nn.one_hot(i, n) * (1.0 - a) + jax.nn.one_hot(i + 1, n) * a


def mean_decode(probs, lo, hi):
    """Decode the expected value of bin distributions.

    Args:
        probs (jnp.ndarray): Bin probabilities, shape (..., n).
        lo (float): First center.
        hi (float): Last center.

    Returns:
        jnp.ndarray: Expected values, shape (...).
    """
    return probs @ bin_centers(lo, hi, probs.shape[-1])


def quantile_decode(probs, lo, hi, q):
    """Decode a quantile of bin distributions, each bin's mass spread uniformly over its width.

    Args:
        probs (jnp.ndarray): Bin probabilities, shape (..., n).
        lo (float): First center.
        hi (float): Last center.
        q (float): Quantile in (0, 1).

    Returns:
        jnp.ndarray: Quantile values, shape (...).
    """
    n = probs.shape[-1]
    d = (hi - lo) / (n - 1)
    edges = lo - 0.5 * d + d * jnp.arange(n + 1)
    cdf = jnp.concatenate([jnp.zeros(probs.shape[:-1] + (1,)), jnp.cumsum(probs, -1)], -1)
    flat = cdf.reshape(-1, n + 1)
    return jax.vmap(lambda c: jnp.interp(q, c, edges))(flat).reshape(probs.shape[:-1])


def loss2(model, x, cond, target, stats):
    """Compute the per-sample Stage 2 loss terms dur, grip and log_T.

    Args:
        model (callable): TimingGripperNet, model(poses (n,2K,12), obs, start) -> (dur (n,K,B), total (n,B), grip (n,N_GRIP)).
        x (PoseState): Poses the network is conditioned on.
        cond (Cond): Conditioning inputs.
        target (Timing): Targets.
        stats (Stats): Scales.

    Returns:
        jnp.ndarray: Terms dur, grip, log_T, shape (n, 3); the loss is their WEIGHTS2-weighted sum.
    """
    dur, total, grip = model(features(x, cond, stats), cond.obs, cond.start)
    ce = lambda logits, y, lo, hi: -jnp.sum(two_hot(y, lo, hi, logits.shape[-1]) * jax.nn.log_softmax(logits), -1)
    return jnp.stack([
        ce(dur, target.log_h, stats.log_h_min, stats.log_h_max).mean(-1),
        optax.sigmoid_binary_cross_entropy(grip, target.grip).mean(-1),
        ce(total, target.log_T, stats.log_T_min, stats.log_T_max),
    ], -1)


def predict_timing(model, x, cond, stats, q=0.5):
    """Predict segment durations at quantile q and gripper commands.

    Args:
        model (callable): TimingGripperNet.
        x (PoseState): Poses, e.g. Stage 1 samples.
        cond (Cond): Conditioning inputs.
        stats (Stats): Scales.
        q (float): Duration quantile; lower is faster.

    Returns:
        tuple: Durations in s, shape (n, K), and gripper commands in {-1, 1}, shape (n, N_GRIP).
    """
    dur, _, grip = model(features(x, cond, stats), cond.obs, cond.start)
    log_h = quantile_decode(jax.nn.softmax(dur, -1), stats.log_h_min, stats.log_h_max, q)
    return jnp.exp(log_h), jnp.where(grip > 0, 1.0, -1.0)


def executor_window(x, h, g, i):
    """Pack one sample as an Executor window: z = log T and logits = log h give back h exactly.

    Args:
        x (PoseState): Poses.
        h (jnp.ndarray): Durations in s, shape (n, K).
        g (jnp.ndarray): Gripper commands, shape (n, N_GRIP).
        i (int): Sample index.

    Returns:
        dict: q_pos (K+1,3), q_rot, H_pos, H_rot (index 0 is ignored by the Executor), z (), logits (K,), gripper (N_GRIP,).
    """
    pos, rot, h = np.asarray(x.pos[i], float), np.asarray(x.rot[i], float), np.asarray(h[i], float)
    pad = lambda a: np.concatenate([np.zeros_like(a[:1]), a])
    return {"q_pos": pad(pos[:K]), "q_rot": pad(rot[:K]), "H_pos": pad(pos[K:]), "H_rot": pad(rot[K:]),
            "z": np.log(h.sum()), "logits": np.log(h), "gripper": np.asarray(g[i], float)}
