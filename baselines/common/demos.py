"""H50 chunk data: Tool Hang demos, DP-T chunk slicing relative to the latest achieved grip-site pose, and scales
(docs/tool_hang/chunk_rfm_plan.md §3)."""

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from baselines.chunk_rfm.flow import ChunkStats
from bezier_rfm.datasets.demos import OBS_KEYS
from bezier_rfm.flow_matching.chunk import Z_POS, Z_ROT, ref_pose_from_obs, to_relative_poses

T_O, T_P = 2, 10


def load_demos(path):
    """Read the observations and absolute actions of all demos, in demo_<i> order.

    Args:
        path (str): RoboMimic HDF5 file with absolute actions.

    Returns:
        list: Per demo, a dict with obs (L, 53) and actions (L, 7), float32.
    """
    with h5py.File(path, "r") as f:
        data = f["data"]
        return [{"obs": np.concatenate([data[f"demo_{i}"]["obs"][k][()] for k in OBS_KEYS], 1).astype(np.float32),
                 "actions": data[f"demo_{i}"]["actions"][()].astype(np.float32)} for i in range(len(data))]


def chunk_index(n):
    """Return the edge-clipped observation and action indices of every anchor t = 0 .. n - 2.

    Args:
        n (int): Demo length.

    Returns:
        tuple: Observation indices (n - 1, T_O) and action indices (n - 1, T_P).
    """
    # DP SequenceSampler with pad_before = T_O - 1 and pad_after = T_A - 1: sequences start at t - 1, t <= n - 2.
    t = np.arange(n - 1)[:, None]
    return np.clip(t + np.arange(1 - T_O, 1), 0, n - 1), np.clip(t - 1 + np.arange(T_P), 0, n - 1)


def to_relative(w):
    """Express the tokens of windows relative to the grip-site pose of their latest observation frame.

    Args:
        w (dict): Windows with raw obs (N, 2, 53), pos (N, T, 3) in m and rot (N, T, 3, 3).

    Returns:
        dict: Same keys with relative pos and rot (float64), plus ref_pos (N, 3) and ref_rot (N, 3, 3).
    """
    out = dict(w)
    out["ref_pos"], out["ref_rot"] = ref_pose_from_obs(w["obs"][:, -1])
    out["pos"], out["rot"] = to_relative_poses(np.asarray(w["pos"], np.float64), np.asarray(w["rot"], np.float64),
                                               out["ref_pos"], out["ref_rot"])
    return out


def chunk_actions_world(demos):
    """Cut all demos into raw DP-T action chunks.

    Args:
        demos (list): Demo dicts from load_demos.

    Returns:
        np.ndarray: Absolute actions, shape (N, T_P, 7), float64.
    """
    return np.concatenate([d["actions"][chunk_index(len(d["obs"]))[1]] for d in demos]).astype(np.float64)


def load_chunks(demos):
    """Cut all demos into raw DP-T chunks with tokens relative to the latest observed grip-site pose.

    Args:
        demos (list): Demo dicts from load_demos.

    Returns:
        dict: Raw obs (N, T_O, 53), relative pos (N, T_P, 3) in m and rot (N, T_P, 3, 3), grip (N, T_P), demo (N,),
            t (N,), ref_pos (N, 3), ref_rot (N, 3, 3).
    """
    obs, demo, t = [], [], []
    for i, d in enumerate(demos):
        oi, _ = chunk_index(len(d["obs"]))
        obs.append(d["obs"][oi])
        demo.append(np.full(len(oi), i))
        t.append(np.arange(len(oi)))
    a = chunk_actions_world(demos)
    rot = Rotation.from_rotvec(a[..., 3:6].reshape(-1, 3)).as_matrix().reshape(a.shape[:2] + (3, 3))
    w = {"obs": np.concatenate(obs), "pos": a[..., :3], "rot": rot, "grip": a[..., 6],
         "demo": np.concatenate(demo), "t": np.concatenate(t)}
    return to_relative(w)


def fit_stats(obs, w):
    """Fit the obs scale and the zero-centered relative position and rotation scales over all tokens.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Relative windows from to_relative.

    Returns:
        ChunkStats: Scales.
    """
    theta = Rotation.from_matrix(w["rot"].reshape(-1, 3, 3)).magnitude()
    return ChunkStats(obs_scale=np.abs(np.concatenate(obs)).max(),
                         pos_scale=np.percentile(np.abs(w["pos"].reshape(-1, 3)), 99, axis=0) / Z_POS,
                         rot_scale=np.percentile(theta, 99) / Z_ROT)


def normalize(w, stats):
    """Scale relative windows: obs by obs_scale, positions by pos_scale (no shift), rotations and gripper unscaled.

    Args:
        w (dict): Relative windows from to_relative.
        stats (ChunkStats): Scales.

    Returns:
        dict: Same keys as w; obs, pos, rot, grip float32.
    """
    out = dict(w)
    out["obs"] = (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)
    out["pos"] = (w["pos"] / np.asarray(stats.pos_scale, np.float64)).astype(np.float32)
    out["rot"] = w["rot"].astype(np.float32)
    out["grip"] = np.asarray(w["grip"]).astype(np.float32)
    return out
