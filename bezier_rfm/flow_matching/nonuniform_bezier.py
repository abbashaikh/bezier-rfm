"""H56 non-uniform Bézier RFM on (R^3 x SO(3) x R x R)^10: control tokens with a relative time tau, posed
relative to the latest achieved grip-site pose along table axes, with a dataset-scaled localized prior
(docs/tool_hang/nonuniform_bezier_rfm_plan.md §4)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bezier_rfm.manifolds import pose

T_P = 10
TERMS = ("pos", "rot", "grip", "tau")
# The plain mean over the 8 tangent coordinates is this mix of the per-term means.
WEIGHTS = np.array([3.0, 3.0, 1.0, 1.0], np.float32) / 8.0


class NonUniformStats(NamedTuple):
    """Scales fitted on all demos: DP's low-dim normalizer, relative pose scales and a per-token tau z-score."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_scale: jnp.ndarray  # (3,), m
    rot_scale: jnp.ndarray  # (), rad
    tau_mean: jnp.ndarray  # (T_P,), s
    tau_std: jnp.ndarray  # (T_P,), s


class NonUniformState(NamedTuple):
    """Control tokens: normalized relative positions, relative rotations, raw gripper values and normalized tau."""

    pos: jnp.ndarray  # (n, T_P, 3)
    rot: jnp.ndarray  # (n, T_P, 3, 3)
    grip: jnp.ndarray  # (n, T_P)
    tau: jnp.ndarray  # (n, T_P)


def sample_prior(key, n, rot_scale):
    """Draw prior tokens: N(0, I) positions, gripper values and tau, rotations Exp(rot_scale eps); tau of token 1 is 0.

    Args:
        key (jax.Array): PRNG key.
        n (int): Number of windows.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        NonUniformState: Prior tokens.
    """
    kp, kr, kg, kt = jax.random.split(key, 4)
    # Local tau0 = 0 windows: tau of token 1 (q[0]) is always 0.
    tau = jax.random.normal(kt, (n, T_P)).at[:, 1].set(0.0)
    rot = pose.rot_exp(rot_scale * jax.random.normal(kr, (n, T_P, 3)))
    return NonUniformState(jax.random.normal(kp, (n, T_P, 3)), rot, jax.random.normal(kg, (n, T_P)), tau)


def geodesic(x0, x1, t, rot_scale):
    """Return the point x_t on the geodesic from x0 to x1 and its constant velocity, rotation part divided by rot_scale.

    Args:
        x0 (NonUniformState): Prior tokens.
        x1 (NonUniformState): Target tokens.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        tuple: x_t (NonUniformState) and velocity [v_p, omega_body / s_r, v_g, v_tau], shape (n, T_P, 8).
    """
    v, w = pose.log(x0.pos, x0.rot, x1.pos, x1.rot)
    dg, dtau = x1.grip - x0.grip, x1.tau - x0.tau
    pos, rot = pose.exp(x0.pos, x0.rot, t[:, None, None] * v, t[:, None, None] * w)
    xt = NonUniformState(pos, rot, x0.grip + t[:, None] * dg, x0.tau + t[:, None] * dtau)
    return xt, jnp.concatenate([v, w / rot_scale, dg[..., None], dtau[..., None]], -1)


def encode(x):
    """Build the 11-D tokens [pos, first two columns of R, grip, tau].

    Args:
        x (NonUniformState): Tokens.

    Returns:
        jnp.ndarray: Tokens, shape (n, T_P, 11).
    """
    rot6 = x.rot[..., :, :2].reshape(x.rot.shape[:-2] + (6,))
    return jnp.concatenate([x.pos, rot6, x.grip[..., None], x.tau[..., None]], -1)


def loss(model, x0, x1, t, obs, rot_scale, valid_mask=None):
    """Compute the per-window MSE of each tangent term (tau of token 1 left out) and the prior-to-target rotation angles.

    Args:
        model (callable): model(tokens (n, T_P, 11), obs (n, 2, D), t (n,)) -> velocities (n, T_P, 8), rotation part / s_r.
        x0 (NonUniformState): Prior tokens.
        x1 (NonUniformState): Target tokens.
        t (jnp.ndarray): Flow times, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        rot_scale (float): Rotation scale s_r in rad.
        valid_mask (jnp.ndarray | None): Tokens that enter the loss, shape (n, T_P) bool; None means all.

    Returns:
        tuple: Term MSEs (n, 4) in TERMS order and physical angles |omega| in rad (n, T_P).
    """
    xt, u = geodesic(x0, x1, t, rot_scale)
    se = (model(encode(xt), obs, t) - u) ** 2
    if valid_mask is not None:
        # Causal attention: masked suffix tokens do not reach the valid prefix, so the mask removes them fully.
        # jnp.where, not a product: a non-finite suffix value times 0 is still NaN.
        m = jnp.asarray(valid_mask, bool)
        tau_m = m & (jnp.arange(T_P) != 1)
        mean = lambda x, mask: jnp.where(mask, x, 0.0).sum(1) / mask.sum(1)
        terms = jnp.stack([mean(se[..., :3].mean(-1), m), mean(se[..., 3:6].mean(-1), m), mean(se[..., 6], m),
                           mean(se[..., 7], tau_m)], -1)
        return terms, rot_scale * jnp.linalg.norm(u[..., 3:6], axis=-1)
    tau_mse = (se[..., 7] * (jnp.arange(T_P) != 1)).sum(1) / (T_P - 1)
    terms = jnp.stack([se[..., :3].mean((1, 2)), se[..., 3:6].mean((1, 2)), se[..., 6].mean(1), tau_mse], -1)
    return terms, rot_scale * jnp.linalg.norm(u[..., 3:6], axis=-1)


def sample(model, x0, obs, nfe, rot_scale):
    """Integrate the flow from t = 0 to 1 with exp-Euler steps and rotation projection; tau of token 1 stays at its prior value.

    Args:
        model (callable): Velocity model (see loss).
        x0 (NonUniformState): Prior tokens.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        nfe (int): Number of steps.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        NonUniformState: Samples at t = 1.
    """
    dt = 1.0 / nfe

    def step(x, k):
        v = model(encode(x), obs, jnp.full(x.grip.shape[:1], k * dt))
        # The model predicts omega / s_r.
        pos, rot = pose.exp(x.pos, x.rot, dt * v[..., :3], dt * rot_scale * v[..., 3:6])
        v_tau = v[..., 7].at[:, 1].set(0.0)
        # Projection removes float32 drift off SO(3).
        return NonUniformState(pos, pose.project_rot(rot), x.grip + dt * v[..., 6], x.tau + dt * v_tau), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(nfe))
    return x1
