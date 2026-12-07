"""H50 dense-chunk RFM on (R^3 x SO(3) x R)^10 (docs/tool_hang/chunk_rfm_plan.md)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.manifolds import pose

T_P = 10
TERMS = ("pos", "rot", "grip")
# The plain mean over the 7 tangent coordinates is this mix of the per-term means.
WEIGHTS = np.array([3.0, 3.0, 1.0], np.float32) / 7.0


class ChunkStats(NamedTuple):
    """Scales of DP's low-dim normalizer, fitted on all demos."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_min: jnp.ndarray  # (3,)
    pos_max: jnp.ndarray  # (3,)


class ChunkState(NamedTuple):
    """Action chunks: normalized positions, rotations and raw gripper values."""

    pos: jnp.ndarray  # (n, T_P, 3)
    rot: jnp.ndarray  # (n, T_P, 3, 3)
    grip: jnp.ndarray  # (n, T_P)


def haar(key, shape):
    """Draw Haar-uniform rotations from normalized Gaussian quaternions.

    Args:
        key (jax.Array): PRNG key.
        shape (tuple): Leading shape.

    Returns:
        jnp.ndarray: Rotation matrices, shape (*shape, 3, 3).
    """
    q = jax.random.normal(key, tuple(shape) + (4,))
    w, x, y, z = jnp.moveaxis(q / jnp.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return jnp.stack([
        jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def sample_prior(key, n, t_p=T_P):
    """Draw prior chunks: N(0, I) positions and gripper values, Haar rotations, independent per step.

    Args:
        key (jax.Array): PRNG key.
        n (int): Number of chunks.
        t_p (int): Number of tokens per chunk.

    Returns:
        ChunkState: Prior chunks.
    """
    kp, kr, kg = jax.random.split(key, 3)
    return ChunkState(jax.random.normal(kp, (n, t_p, 3)), haar(kr, (n, t_p)), jax.random.normal(kg, (n, t_p)))


def geodesic(x0, x1, t):
    """Return the point x_t on the geodesic from x0 to x1 and its constant velocity.

    Args:
        x0 (ChunkState): Prior chunks.
        x1 (ChunkState): Target chunks.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).

    Returns:
        tuple: x_t (ChunkState) and velocity [v_p, omega_body, v_g], shape (n, T_P, 7).
    """
    v, w = pose.log(x0.pos, x0.rot, x1.pos, x1.rot)
    dg = x1.grip - x0.grip
    pos, rot = pose.exp(x0.pos, x0.rot, t[:, None, None] * v, t[:, None, None] * w)
    return ChunkState(pos, rot, x0.grip + t[:, None] * dg), jnp.concatenate([v, w, dg[..., None]], -1)


def encode(x):
    """Build the 10-D action tokens [pos, first two columns of R, grip].

    Args:
        x (ChunkState): Chunks.

    Returns:
        jnp.ndarray: Tokens, shape (n, T_P, 10).
    """
    rot6 = x.rot[..., :, :2].reshape(x.rot.shape[:-2] + (6,))
    return jnp.concatenate([x.pos, rot6, x.grip[..., None]], -1)


def loss(model, x0, x1, t, obs):
    """Compute the per-chunk MSE of each tangent term and the prior-to-target rotation angles.

    Args:
        model (callable): model(tokens (n, T_P, 10), obs (n, 2, D), t (n,)) -> velocities (n, T_P, 7).
        x0 (ChunkState): Prior chunks.
        x1 (ChunkState): Target chunks.
        t (jnp.ndarray): Flow times, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).

    Returns:
        tuple: Term MSEs (n, 3) in TERMS order and angles |omega| (n, T_P).
    """
    xt, u = geodesic(x0, x1, t)
    se = (model(encode(xt), obs, t) - u) ** 2
    terms = jnp.stack([se[..., :3].mean((1, 2)), se[..., 3:6].mean((1, 2)), se[..., 6].mean(1)], -1)
    return terms, jnp.linalg.norm(u[..., 3:6], axis=-1)


def sample(model, x0, obs, nfe):
    """Integrate the flow from t = 0 to 1 with exp-Euler steps and rotation projection.

    Args:
        model (callable): Velocity model (see loss).
        x0 (ChunkState): Prior chunks.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        nfe (int): Number of steps.

    Returns:
        ChunkState: Samples at t = 1.
    """
    dt = 1.0 / nfe

    def step(x, k):
        v = model(encode(x), obs, jnp.full(x.grip.shape[:1], k * dt))
        pos, rot = pose.exp(x.pos, x.rot, dt * v[..., :3], dt * v[..., 3:6])
        # Projection removes float32 drift off SO(3).
        return ChunkState(pos, pose.project_rot(rot), x.grip + dt * v[..., 6]), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(nfe))
    return x1


def to_actions(x, stats):
    """Convert chunks to absolute OSC_POSE actions [pos (m), world rotation vector, raw grip].

    Args:
        x (ChunkState): Chunks (host or device arrays).
        stats (ChunkStats): Scales.

    Returns:
        np.ndarray: Actions, shape (n, T_P, 7).
    """
    lo, hi = np.asarray(stats.pos_min, np.float64), np.asarray(stats.pos_max, np.float64)
    pos = (np.asarray(x.pos, np.float64) + 1.0) / 2.0 * (hi - lo) + lo
    rot = np.asarray(x.rot, np.float64)
    # Same rotation-vector convention as executor.to_commands; SciPy handles angles at pi.
    rv = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape[:-2] + (3,))
    return np.concatenate([pos, rv, np.asarray(x.grip, np.float64)[..., None]], -1)
