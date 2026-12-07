"""H51 Euclidean DDPM on 10-D DP-T action chunks, as diffusers 0.11.1 with DP-T settings (docs/tool_hang/ddpm_plan.md)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

T_P = 10
TERMS = ("pos", "rot6d", "grip")
# The plain mean over the 10 coordinates is this mix of the per-term means (NumPy: no CUDA init in env workers).
WEIGHTS = np.array([3.0, 6.0, 1.0], np.float32) / 10.0


class Schedule(NamedTuple):
    """DDPM schedule arrays, each shape (K,), float32 NumPy."""

    betas: np.ndarray
    alphas: np.ndarray
    alpha_bar: np.ndarray
    post_var: np.ndarray  # fixed_small posterior variance


def make_schedule(k=100):
    """Build the squaredcos_cap_v2 schedule.

    Args:
        k (int): Number of diffusion steps.

    Returns:
        Schedule: Schedule arrays.
    """
    f = lambda s: np.cos((s + 0.008) / 1.008 * np.pi / 2) ** 2
    s = np.arange(k + 1) / k
    # Rounding as diffusers: betas from float64 to float32, then everything else in float32.
    betas = np.minimum(1.0 - f(s[1:]) / f(s[:-1]), 0.999).astype(np.float32)
    alphas = np.float32(1.0) - betas
    alpha_bar = np.cumprod(alphas, dtype=np.float32)
    prev = np.concatenate([np.ones(1, np.float32), alpha_bar[:-1]])
    # diffusers clamps the fixed_small variance (0 at k = 0) to 1e-20.
    post_var = np.maximum((1.0 - prev) / (1.0 - alpha_bar) * betas, np.float32(1e-20))
    return Schedule(betas, alphas, alpha_bar, post_var)


def add_noise(sched, x0, eps, k):
    """Corrupt clean chunks to diffusion step k.

    Args:
        sched (Schedule): Schedule.
        x0 (jnp.ndarray): Clean chunks, shape (n, T_P, 10).
        eps (jnp.ndarray): Gaussian noise, shape (n, T_P, 10).
        k (jnp.ndarray): Integer steps, shape (n,).

    Returns:
        jnp.ndarray: Noisy chunks x_k, shape (n, T_P, 10).
    """
    ab = jnp.asarray(sched.alpha_bar)[k][:, None, None]
    return jnp.sqrt(ab) * x0 + jnp.sqrt(1.0 - ab) * eps


def _x0_hat(ab, eps_hat, x):
    return jnp.clip((x - jnp.sqrt(1.0 - ab) * eps_hat) / jnp.sqrt(ab), -1.0, 1.0)


def ddpm_step(sched, eps_hat, k, x, z):
    """Take one DDPM reverse step from k to k - 1 (clip_sample, fixed_small).

    Args:
        sched (Schedule): Schedule.
        eps_hat (jnp.ndarray): Predicted noise, shape (n, T_P, 10).
        k (jnp.ndarray): Integer step, scalar.
        x (jnp.ndarray): Chunks x_k, shape (n, T_P, 10).
        z (jnp.ndarray): Gaussian noise, shape (n, T_P, 10).

    Returns:
        jnp.ndarray: Chunks x_{k-1}, shape (n, T_P, 10).
    """
    alpha_bar = jnp.asarray(sched.alpha_bar)
    ab = alpha_bar[k]
    ab_prev = jnp.where(k > 0, alpha_bar[k - 1], 1.0)
    beta, alpha = jnp.asarray(sched.betas)[k], jnp.asarray(sched.alphas)[k]
    mean = (jnp.sqrt(ab_prev) * beta / (1.0 - ab)) * _x0_hat(ab, eps_hat, x) \
        + (jnp.sqrt(alpha) * (1.0 - ab_prev) / (1.0 - ab)) * x
    return mean + jnp.where(k > 0, jnp.sqrt(jnp.asarray(sched.post_var)[k]), 0.0) * z


def ddim_timesteps(n, k=100):
    """Return diffusers' DDIM grid with steps_offset = 0, from high to low.

    Args:
        n (int): Number of sampler steps.
        k (int): Number of diffusion steps.

    Returns:
        np.ndarray: Integer steps, shape (n,).
    """
    return np.arange(n)[::-1] * (k // n)


def ddim_step(sched, eps_hat, k, k_prev, x):
    """Take one deterministic DDIM step (eta = 0, clip_sample, set_alpha_to_one).

    Args:
        sched (Schedule): Schedule.
        eps_hat (jnp.ndarray): Predicted noise, shape (n, T_P, 10).
        k (jnp.ndarray): Integer step, scalar.
        k_prev (jnp.ndarray): Next integer step, scalar; negative at the last step.
        x (jnp.ndarray): Chunks x_k, shape (n, T_P, 10).

    Returns:
        jnp.ndarray: Chunks x_{k_prev}, shape (n, T_P, 10).
    """
    alpha_bar = jnp.asarray(sched.alpha_bar)
    ab_prev = jnp.where(k_prev >= 0, alpha_bar[k_prev], 1.0)
    # The direction term uses the raw eps_hat (diffusers use_clipped_model_output = False).
    return jnp.sqrt(ab_prev) * _x0_hat(alpha_bar[k], eps_hat, x) + jnp.sqrt(1.0 - ab_prev) * eps_hat


def encode_rot6d(rot):
    """Encode rotations as their first two rows (PyTorch3D and DP convention).

    Args:
        rot (jnp.ndarray): Rotation matrices, shape (..., 3, 3).

    Returns:
        jnp.ndarray: rot6d vectors, shape (..., 6).
    """
    return rot[..., :2, :].reshape(rot.shape[:-2] + (6,))


def decode_rot6d(r6):
    """Decode rot6d vectors to rotation matrices by Gram-Schmidt (PyTorch3D rotation_6d_to_matrix).

    Args:
        r6 (jnp.ndarray): rot6d vectors, shape (..., 6).

    Returns:
        jnp.ndarray: Rotation matrices with the rows b1, b2, b3, shape (..., 3, 3).
    """
    a1, a2 = r6[..., :3], r6[..., 3:]
    b1 = a1 / jnp.maximum(jnp.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / jnp.maximum(jnp.linalg.norm(b2, axis=-1, keepdims=True), 1e-8)
    return jnp.stack([b1, b2, jnp.cross(b1, b2)], -2)


def encode(pos, rot, grip):
    """Build the 10-D DDPM chunk vectors [pos, rot6d, grip].

    Args:
        pos (jnp.ndarray): Normalized positions, shape (..., T_P, 3).
        rot (jnp.ndarray): Rotation matrices, shape (..., T_P, 3, 3).
        grip (jnp.ndarray): Raw gripper values, shape (..., T_P).

    Returns:
        jnp.ndarray: Chunk vectors, shape (..., T_P, 10).
    """
    return jnp.concatenate([pos, encode_rot6d(rot), grip[..., None]], -1)


def to_actions(x, stats):
    """Convert chunk vectors to absolute OSC_POSE actions [pos (m), world rotation vector, raw grip].

    Args:
        x (np.ndarray): Chunk vectors (host or device array), shape (n, T_P, 10).
        stats (ChunkStats): Scales.

    Returns:
        np.ndarray: Actions, shape (n, T_P, 7).
    """
    x = np.asarray(x)
    lo, hi = np.asarray(stats.pos_min, np.float64), np.asarray(stats.pos_max, np.float64)
    pos = (x[..., :3].astype(np.float64) + 1.0) / 2.0 * (hi - lo) + lo
    rot = np.asarray(decode_rot6d(jnp.asarray(x[..., 3:9])), np.float64)
    # Same rotation-vector convention as chunk.to_actions; SciPy handles angles at pi.
    rv = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape[:-2] + (3,))
    return np.concatenate([pos, rv, x[..., 9:].astype(np.float64)], -1)


def loss(model, sched, x0, eps, k, obs):
    """Compute the per-chunk eps-prediction MSE of each term.

    Args:
        model (callable): model(x_k (n, T_P, 10), obs (n, 2, D), k (n,) float) -> eps_hat (n, T_P, 10).
        sched (Schedule): Schedule.
        x0 (jnp.ndarray): Clean chunks, shape (n, T_P, 10).
        eps (jnp.ndarray): Gaussian noise, shape (n, T_P, 10).
        k (jnp.ndarray): Integer steps, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).

    Returns:
        jnp.ndarray: Term MSEs in TERMS order, shape (n, 3).
    """
    se = (model(add_noise(sched, x0, eps, k), obs, k.astype(jnp.float32)) - eps) ** 2
    return jnp.stack([se[..., :3].mean((1, 2)), se[..., 3:9].mean((1, 2)), se[..., 9].mean(1)], -1)


def sample(model, sched, key, obs, ddim_steps=None):
    """Draw chunks with 100-step DDPM, or with deterministic DDIM on diffusers' grid.

    Args:
        model (callable): Noise model (see loss).
        sched (Schedule): Schedule.
        key (jax.Array): PRNG key.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        ddim_steps (int): Number of DDIM steps; None for DDPM over all K steps.

    Returns:
        jnp.ndarray: Chunks x_0, shape (n, T_P, 10).
    """
    n, n_k = obs.shape[0], len(sched.betas)
    kx, kz = jax.random.split(key)
    x = jax.random.normal(kx, (n, T_P, 10))
    eps_hat = lambda x, k: model(x, obs, jnp.full((n,), k, jnp.float32))
    if ddim_steps is None:
        def step(x, inp):
            k, kk = inp
            return ddpm_step(sched, eps_hat(x, k), k, x, jax.random.normal(kk, x.shape)), None

        x, _ = jax.lax.scan(step, x, (jnp.arange(n_k - 1, -1, -1), jax.random.split(kz, n_k)))
    else:
        grid = ddim_timesteps(ddim_steps, n_k)

        def step(x, inp):
            k, k_prev = inp
            return ddim_step(sched, eps_hat(x, k), k, k_prev, x), None

        x, _ = jax.lax.scan(step, x, (jnp.asarray(grid), jnp.asarray(grid - n_k // ddim_steps)))
    return x
