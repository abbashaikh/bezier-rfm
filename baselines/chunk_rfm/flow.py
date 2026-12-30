"""H50 dense-chunk RFM on (R^3 x SO(3) x R)^10 (docs/tool_hang/chunk_rfm_plan.md): the RFMP / discrete-chunk RFM baseline,
with tokens relative to the latest achieved grip-site pose along table axes and a dataset-scaled localized prior."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bezier_rfm.flow_matching.chunk import ChunkState
from bezier_rfm.manifolds import pose

T_P = 10
TERMS = ("pos", "rot", "grip")
# The plain mean over the 7 tangent coordinates is this mix of the per-term means.
WEIGHTS = np.array([3.0, 3.0, 1.0], np.float32) / 7.0


class ChunkStats(NamedTuple):
    """Scales fitted on all demos: DP's low-dim normalizer and relative pose scales."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_scale: jnp.ndarray  # (3,), m
    rot_scale: jnp.ndarray  # (), rad


def sample_prior(key, n, rot_scale, t_p=T_P):
    """Draw prior chunks: N(0, I) positions and gripper values, rotations Exp(rot_scale eps).

    Args:
        key (jax.Array): PRNG key.
        n (int): Number of chunks.
        rot_scale (float): Rotation scale s_r in rad.
        t_p (int): Number of tokens per chunk.

    Returns:
        ChunkState: Prior chunks.
    """
    kp, kr, kg = jax.random.split(key, 3)
    rot = pose.rot_exp(rot_scale * jax.random.normal(kr, (n, t_p, 3)))
    return ChunkState(jax.random.normal(kp, (n, t_p, 3)), rot, jax.random.normal(kg, (n, t_p)))


def geodesic(x0, x1, t, rot_scale):
    """Return the point x_t on the geodesic from x0 to x1 and its constant velocity, rotation part divided by rot_scale.

    Args:
        x0 (ChunkState): Prior chunks.
        x1 (ChunkState): Target chunks.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        tuple: x_t (ChunkState) and velocity [v_p, omega_body / s_r, v_g], shape (n, T_P, 7).
    """
    v, w = pose.log(x0.pos, x0.rot, x1.pos, x1.rot)
    dg = x1.grip - x0.grip
    pos, rot = pose.exp(x0.pos, x0.rot, t[:, None, None] * v, t[:, None, None] * w)
    return ChunkState(pos, rot, x0.grip + t[:, None] * dg), jnp.concatenate([v, w / rot_scale, dg[..., None]], -1)


def encode(x):
    """Build the 10-D action tokens [pos, first two columns of R, grip].

    Args:
        x (ChunkState): Chunks.

    Returns:
        jnp.ndarray: Tokens, shape (n, T_P, 10).
    """
    rot6 = x.rot[..., :, :2].reshape(x.rot.shape[:-2] + (6,))
    return jnp.concatenate([x.pos, rot6, x.grip[..., None]], -1)


def loss(model, x0, x1, t, obs, rot_scale):
    """Compute the per-chunk MSE of each tangent term and the prior-to-target rotation angles.

    Args:
        model (callable): model(tokens (n, T_P, 10), obs (n, 2, D), t (n,)) -> velocities (n, T_P, 7), rotation part / s_r.
        x0 (ChunkState): Prior chunks.
        x1 (ChunkState): Target chunks.
        t (jnp.ndarray): Flow times, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        tuple: Term MSEs (n, 3) in TERMS order and physical angles |omega| in rad (n, T_P).
    """
    xt, u = geodesic(x0, x1, t, rot_scale)
    se = (model(encode(xt), obs, t) - u) ** 2
    terms = jnp.stack([se[..., :3].mean((1, 2)), se[..., 3:6].mean((1, 2)), se[..., 6].mean(1)], -1)
    return terms, rot_scale * jnp.linalg.norm(u[..., 3:6], axis=-1)


def sample(model, x0, obs, nfe, rot_scale):
    """Integrate the flow from t = 0 to 1 with exp-Euler steps and rotation projection.

    Args:
        model (callable): Velocity model (see loss).
        x0 (ChunkState): Prior chunks.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        nfe (int): Number of steps.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        ChunkState: Samples at t = 1.
    """
    dt = 1.0 / nfe

    def step(x, k):
        v = model(encode(x), obs, jnp.full(x.grip.shape[:1], k * dt))
        # The model predicts omega / s_r.
        pos, rot = pose.exp(x.pos, x.rot, dt * v[..., :3], dt * rot_scale * v[..., 3:6])
        # Projection removes float32 drift off SO(3).
        return ChunkState(pos, pose.project_rot(rot), x.grip + dt * v[..., 6]), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(nfe))
    return x1
