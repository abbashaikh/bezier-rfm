"""Token helpers shared by the non-uniform Bézier policy and the chunk baselines: Haar rotations, the
(pos, rot, grip) token state and the conversion to absolute OSC actions."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation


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


def to_actions(x, stats):
    """Convert chunks to absolute OSC_POSE actions [pos (m), world rotation vector, raw grip].

    Args:
        x (ChunkState): Chunks (host or device arrays).
        stats (NamedTuple): Scales with pos_min and pos_max, shape (3,) each.

    Returns:
        np.ndarray: Actions, shape (n, T_P, 7).
    """
    lo, hi = np.asarray(stats.pos_min, np.float64), np.asarray(stats.pos_max, np.float64)
    pos = (np.asarray(x.pos, np.float64) + 1.0) / 2.0 * (hi - lo) + lo
    rot = np.asarray(x.rot, np.float64)
    # Same rotation-vector convention as executor.to_commands; SciPy handles angles at pi.
    rv = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape[:-2] + (3,))
    return np.concatenate([pos, rv, np.asarray(x.grip, np.float64)[..., None]], -1)
