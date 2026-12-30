"""Token helpers shared by the non-uniform Bézier policy and the chunk baselines: the (pos, rot, grip) token state, the
relative-pose frame maps and the conversion to absolute OSC actions."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

EEF_POS, EEF_QUAT = slice(44, 47), slice(47, 51)  # robot0_eef_pos, robot0_eef_quat (xyzw) in the 53-D obs
# robot0_eef_quat is the grip-site (OSC_POSE action) frame rotated by +90 deg about body z.
R_FIX = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
Z_POS = 2.5758293  # 99th percentile of |N(0, 1)|
Z_ROT = 3.3682142  # 99th percentile of the chi distribution with 3 degrees of freedom


class ChunkState(NamedTuple):
    """Action chunks: normalized positions, rotations and raw gripper values."""

    pos: jnp.ndarray  # (n, T_P, 3)
    rot: jnp.ndarray  # (n, T_P, 3, 3)
    grip: jnp.ndarray  # (n, T_P)


def ref_pose_from_obs(obs):
    """Return the grip-site pose of unnormalized observation frames.

    Args:
        obs (np.ndarray): Observation frames, shape (..., 53).

    Returns:
        tuple: Positions (..., 3) in m and rotations (..., 3, 3), float64.
    """
    obs = np.asarray(obs, np.float64)
    quat = obs[..., EEF_QUAT]
    rot = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(quat.shape[:-1] + (3, 3))
    return obs[..., EEF_POS], rot @ R_FIX


def to_relative_poses(pos, rot, ref_pos, ref_rot):
    """Express token poses relative to a reference pose along table axes.

    Args:
        pos (np.ndarray): Positions, shape (n, T, 3).
        rot (np.ndarray): Rotations, shape (n, T, 3, 3).
        ref_pos (np.ndarray): Reference positions, shape (n, 3).
        ref_rot (np.ndarray): Reference rotations, shape (n, 3, 3).

    Returns:
        tuple: Relative positions (n, T, 3) and rotations R R_ref^T (n, T, 3, 3).
    """
    return pos - ref_pos[:, None], rot @ np.swapaxes(ref_rot, -1, -2)[:, None]


def to_world_poses(rel_pos, rel_rot, ref_pos, ref_rot):
    """Map relative token poses back to the world frame.

    Args:
        rel_pos (np.ndarray): Relative positions, shape (n, T, 3).
        rel_rot (np.ndarray): Relative rotations, shape (n, T, 3, 3).
        ref_pos (np.ndarray): Reference positions, shape (n, 3).
        ref_rot (np.ndarray): Reference rotations, shape (n, 3, 3).

    Returns:
        tuple: World positions (n, T, 3) and rotations (n, T, 3, 3).
    """
    return rel_pos + ref_pos[:, None], rel_rot @ ref_rot[:, None]


def world_poses_to_actions(pos_m, rot, grip):
    """Convert world-frame decoded poses to absolute OSC_POSE actions [pos (m), world rotation vector, grip].

    Args:
        pos_m (np.ndarray): Positions in m, shape (..., 3).
        rot (np.ndarray): Rotations, shape (..., 3, 3).
        grip (np.ndarray): Gripper commands, shape (...,).

    Returns:
        np.ndarray: Actions, shape (..., 7).
    """
    rot = np.asarray(rot, np.float64)
    # Same rotation-vector convention as executor.to_commands; SciPy handles angles at pi.
    rv = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape[:-2] + (3,))
    return np.concatenate([np.asarray(pos_m, np.float64), rv, np.asarray(grip, np.float64)[..., None]], -1)
