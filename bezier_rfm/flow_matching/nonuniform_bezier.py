"""H56 non-uniform Bézier RFM on (R^3 x SO(3) x R x R)^10: control tokens with a relative time tau
(docs/tool_hang/nonuniform_bezier_rfm_plan.md §4)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bezier_rfm.flow_matching.chunk import haar
from bezier_rfm.manifolds import pose

T_P = 10
TERMS = ("pos", "rot", "grip", "tau")
# The plain mean over the 8 tangent coordinates is this mix of the per-term means.
WEIGHTS = np.array([3.0, 3.0, 1.0, 1.0], np.float32) / 8.0


class NonUniformStats(NamedTuple):
    """Scales fitted on all demos: DP's low-dim normalizer plus a per-token tau z-score."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_min: jnp.ndarray  # (3,)
    pos_max: jnp.ndarray  # (3,)
    tau_mean: jnp.ndarray  # (T_P,), s
    tau_std: jnp.ndarray  # (T_P,), s


class NonUniformState(NamedTuple):
    """Control tokens: normalized positions, rotations, raw gripper values and normalized tau."""

    pos: jnp.ndarray  # (n, T_P, 3)
    rot: jnp.ndarray  # (n, T_P, 3, 3)
    grip: jnp.ndarray  # (n, T_P)
    tau: jnp.ndarray  # (n, T_P)


def sample_prior(key, n, fix_tau0=False):
    """Draw prior tokens: N(0, I) positions, gripper values and tau, Haar rotations, independent per token.

    Args:
        key (jax.Array): PRNG key.
        n (int): Number of windows.
        fix_tau0 (bool): Set tau of token 1 (q[0]) to 0.

    Returns:
        NonUniformState: Prior tokens.
    """
    kp, kr, kg, kt = jax.random.split(key, 4)
    tau = jax.random.normal(kt, (n, T_P))
    if fix_tau0:
        tau = tau.at[:, 1].set(0.0)
    return NonUniformState(jax.random.normal(kp, (n, T_P, 3)), haar(kr, (n, T_P)), jax.random.normal(kg, (n, T_P)), tau)


def geodesic(x0, x1, t):
    """Return the point x_t on the geodesic from x0 to x1 and its constant velocity.

    Args:
        x0 (NonUniformState): Prior tokens.
        x1 (NonUniformState): Target tokens.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).

    Returns:
        tuple: x_t (NonUniformState) and velocity [v_p, omega_body, v_g, v_tau], shape (n, T_P, 8).
    """
    v, w = pose.log(x0.pos, x0.rot, x1.pos, x1.rot)
    dg, dtau = x1.grip - x0.grip, x1.tau - x0.tau
    pos, rot = pose.exp(x0.pos, x0.rot, t[:, None, None] * v, t[:, None, None] * w)
    xt = NonUniformState(pos, rot, x0.grip + t[:, None] * dg, x0.tau + t[:, None] * dtau)
    return xt, jnp.concatenate([v, w, dg[..., None], dtau[..., None]], -1)


def encode(x):
    """Build the 11-D tokens [pos, first two columns of R, grip, tau].

    Args:
        x (NonUniformState): Tokens.

    Returns:
        jnp.ndarray: Tokens, shape (n, T_P, 11).
    """
    rot6 = x.rot[..., :, :2].reshape(x.rot.shape[:-2] + (6,))
    return jnp.concatenate([x.pos, rot6, x.grip[..., None], x.tau[..., None]], -1)


def loss(model, x0, x1, t, obs, fix_tau0=False, valid_mask=None):
    """Compute the per-window MSE of each tangent term and the prior-to-target rotation angles.

    Args:
        model (callable): model(tokens (n, T_P, 11), obs (n, 2, D), t (n,)) -> velocities (n, T_P, 8).
        x0 (NonUniformState): Prior tokens.
        x1 (NonUniformState): Target tokens.
        t (jnp.ndarray): Flow times, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        fix_tau0 (bool): Leave tau of token 1 (q[0]) out of the tau MSE.
        valid_mask (jnp.ndarray | None): Tokens that enter the loss, shape (n, T_P) bool; None means all.

    Returns:
        tuple: Term MSEs (n, 4) in TERMS order and angles |omega| (n, T_P).
    """
    xt, u = geodesic(x0, x1, t)
    se = (model(encode(xt), obs, t) - u) ** 2
    if valid_mask is not None:
        # Causal attention: masked suffix tokens do not reach the valid prefix, so the mask removes them fully.
        # jnp.where, not a product: a non-finite suffix value times 0 is still NaN.
        m = jnp.asarray(valid_mask, bool)
        tau_m = m & (jnp.arange(T_P) != 1) if fix_tau0 else m
        mean = lambda x, mask: jnp.where(mask, x, 0.0).sum(1) / mask.sum(1)
        terms = jnp.stack([mean(se[..., :3].mean(-1), m), mean(se[..., 3:6].mean(-1), m), mean(se[..., 6], m),
                           mean(se[..., 7], tau_m)], -1)
        return terms, jnp.linalg.norm(u[..., 3:6], axis=-1)
    if fix_tau0:
        tau_mse = (se[..., 7] * (jnp.arange(T_P) != 1)).sum(1) / (T_P - 1)
    else:
        tau_mse = se[..., 7].mean(1)
    terms = jnp.stack([se[..., :3].mean((1, 2)), se[..., 3:6].mean((1, 2)), se[..., 6].mean(1), tau_mse], -1)
    return terms, jnp.linalg.norm(u[..., 3:6], axis=-1)


def sample(model, x0, obs, nfe, fix_tau0=False):
    """Integrate the flow from t = 0 to 1 with exp-Euler steps and rotation projection.

    Args:
        model (callable): Velocity model (see loss).
        x0 (NonUniformState): Prior tokens.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        nfe (int): Number of steps.
        fix_tau0 (bool): Keep tau of token 1 (q[0]) at its prior value.

    Returns:
        NonUniformState: Samples at t = 1.
    """
    dt = 1.0 / nfe

    def step(x, k):
        v = model(encode(x), obs, jnp.full(x.grip.shape[:1], k * dt))
        pos, rot = pose.exp(x.pos, x.rot, dt * v[..., :3], dt * v[..., 3:6])
        v_tau = v[..., 7].at[:, 1].set(0.0) if fix_tau0 else v[..., 7]
        # Projection removes float32 drift off SO(3).
        return NonUniformState(pos, pose.project_rot(rot), x.grip + dt * v[..., 6], x.tau + dt * v_tau), None

    x1, _ = jax.lax.scan(step, x0, jnp.arange(nfe))
    return x1
