"""Relative-pose non-uniform Bézier RFM: control tokens relative to the latest achieved grip-site pose along table axes,
with a dataset-scaled localized prior (docs/tool_hang/tmp/relative_pose_plan.md §2)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.manifolds import pose

T_P = nub.T_P
EEF_POS, EEF_QUAT = slice(44, 47), slice(47, 51)  # robot0_eef_pos, robot0_eef_quat (xyzw) in the 53-D obs
# robot0_eef_quat is the grip-site (OSC_POSE action) frame rotated by +90 deg about body z.
R_FIX = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
Z_POS = 2.5758293  # 99th percentile of |N(0, 1)|
Z_ROT = 3.3682142  # 99th percentile of the chi distribution with 3 degrees of freedom


class RelNonUniformStats(NamedTuple):
    """Scales fitted on all demos: DP's low-dim normalizer, relative pose scales and a per-token tau z-score."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_scale: jnp.ndarray  # (3,), m
    rot_scale: jnp.ndarray  # (), rad
    tau_mean: jnp.ndarray  # (T_P,), s
    tau_std: jnp.ndarray  # (T_P,), s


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


def load_rel_windows(fits_dir, obs, demo_ids):
    """Read the local windows and express their tokens relative to the latest observed grip-site pose.

    Args:
        fits_dir (Path): Directory of demo_<i>.hdf5 window fits.
        obs (list): Per demo, observations (L, 53).
        demo_ids (list): Demo indices, same order as obs.

    Returns:
        dict: Keys of nb.load_windows with relative pos (N, T_P, 3) and rot (N, T_P, 3, 3), plus ref_pos (N, 3), ref_rot (N, 3, 3).
    """
    w = nb.load_windows(fits_dir, obs, demo_ids)
    w["ref_pos"], w["ref_rot"] = ref_pose_from_obs(w["obs"][:, -1])
    w["pos"], w["rot"] = to_relative_poses(w["pos"], w["rot"], w["ref_pos"], w["ref_rot"])
    return w


def fit_rel_stats(obs, w):
    """Fit the obs scale, the relative pose scales and the per-token tau mean and std over valid tokens.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Windows from load_rel_windows.

    Returns:
        RelNonUniformStats: Scales.
    """
    base = nb.fit_stats(obs, w)
    valid = w["valid_mask"]
    theta = Rotation.from_matrix(w["rot"][valid]).magnitude()
    return RelNonUniformStats(obs_scale=base.obs_scale, pos_scale=np.percentile(np.abs(w["pos"][valid]), 99, axis=0) / Z_POS,
                              rot_scale=np.percentile(theta, 99) / Z_ROT, tau_mean=base.tau_mean, tau_std=base.tau_std)


def normalize_rel(w, stats):
    """Scale windows: obs by obs_scale, relative positions by pos_scale (no shift), gripper unscaled, tau by its z-score.

    Args:
        w (dict): Windows from load_rel_windows.
        stats (RelNonUniformStats): Scales.

    Returns:
        dict: Same keys as w; obs, pos, rot, grip, tau float32.
    """
    out = dict(w)
    out["obs"] = (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)
    out["pos"] = (w["pos"] / np.asarray(stats.pos_scale, np.float64)).astype(np.float32)
    out["rot"] = w["rot"].astype(np.float32)
    out["grip"] = w["grip"].astype(np.float32)
    out["tau"] = ((w["tau"] - np.asarray(stats.tau_mean, np.float64)) / np.asarray(stats.tau_std, np.float64)).astype(np.float32)
    return out


def unnormalize_rel_pos(pos, stats):
    """Map normalized relative positions back to metres.

    Args:
        pos (np.ndarray): Normalized relative positions, shape (..., 3).
        stats (RelNonUniformStats): Scales.

    Returns:
        np.ndarray: Relative positions in m, shape (..., 3), float64.
    """
    return np.asarray(pos, np.float64) * np.asarray(stats.pos_scale, np.float64)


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
    tau = jax.random.normal(kt, (n, T_P)).at[:, 1].set(0.0)
    rot = pose.rot_exp(rot_scale * jax.random.normal(kr, (n, T_P, 3)))
    return nub.NonUniformState(jax.random.normal(kp, (n, T_P, 3)), rot, jax.random.normal(kg, (n, T_P)), tau)


def geodesic(x0, x1, t, rot_scale):
    """Return the point x_t on the geodesic from x0 to x1 and its velocity with the rotation part divided by rot_scale.

    Args:
        x0 (NonUniformState): Prior tokens.
        x1 (NonUniformState): Target tokens.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        tuple: x_t (NonUniformState) and velocity [v_p, omega_body / s_r, v_g, v_tau], shape (n, T_P, 8).
    """
    xt, u = nub.geodesic(x0, x1, t)
    return xt, u.at[..., 3:6].divide(rot_scale)


def _physical(model, rot_scale):
    # The model predicts omega / s_r; this wrapper returns omega in rad, as nub.loss and nub.sample expect.
    return lambda tok, obs, t: model(tok, obs, t).at[..., 3:6].multiply(rot_scale)


def loss(model, x0, x1, t, obs, rot_scale, valid_mask=None):
    """Compute the per-window MSE of each tangent term on the rot-scaled target and the physical rotation angles.

    Args:
        model (callable): model(tokens (n, T_P, 11), obs (n, 2, D), t (n,)) -> velocities (n, T_P, 8), rotation part / s_r.
        x0 (NonUniformState): Prior tokens.
        x1 (NonUniformState): Target tokens.
        t (jnp.ndarray): Flow times, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        rot_scale (float): Rotation scale s_r in rad.
        valid_mask (jnp.ndarray | None): Tokens that enter the loss, shape (n, T_P) bool; None means all.

    Returns:
        tuple: Term MSEs (n, 4) in TERMS order and angles |omega| in rad (n, T_P).
    """
    terms, theta = nub.loss(_physical(model, rot_scale), x0, x1, t, obs, valid_mask)
    # (s m - omega)^2 = s^2 (m - omega / s)^2, so dividing the physical rotation MSE by s^2 gives the scaled-target MSE.
    return terms.at[:, 1].divide(rot_scale ** 2), theta


def sample(model, x0, obs, nfe, rot_scale):
    """Integrate the flow from t = 0 to 1 with exp-Euler steps, multiplying the predicted rotation velocity by rot_scale.

    Args:
        model (callable): Velocity model (see loss).
        x0 (NonUniformState): Prior tokens.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        nfe (int): Number of steps.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        NonUniformState: Samples at t = 1.
    """
    return nub.sample(_physical(model, rot_scale), x0, obs, nfe)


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
    # Same rotation-vector convention as chunk.to_actions; SciPy handles angles at pi.
    rv = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(rot.shape[:-2] + (3,))
    return np.concatenate([np.asarray(pos_m, np.float64), rv, np.asarray(grip, np.float64)[..., None]], -1)
