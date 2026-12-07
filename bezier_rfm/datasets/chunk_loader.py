"""H50 chunk data: Tool Hang demos, DP scales, and DP-T chunk slicing (docs/tool_hang/chunk_rfm_plan.md §3)."""

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.datasets.windows import OBS_KEYS
from bezier_rfm.flow_matching.chunk import ChunkStats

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


def fit_stats(demos):
    """Fit DP's low-dim scales: one global obs scale, and the position range.

    Args:
        demos (list): Demo dicts from load_demos.

    Returns:
        ChunkStats: Scales.
    """
    obs = np.concatenate([d["obs"] for d in demos])
    pos = np.concatenate([d["actions"][:, :3] for d in demos])
    return ChunkStats(obs_scale=np.abs(obs).max(), pos_min=pos.min(0), pos_max=pos.max(0))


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


def make_chunks(demos, stats):
    """Cut all demos into normalized DP-T chunks.

    Args:
        demos (list): Demo dicts from load_demos.
        stats (ChunkStats): Scales.

    Returns:
        dict: obs (N, T_O, 53), pos (N, T_P, 3) in [-1, 1], rot (N, T_P, 3, 3), grip (N, T_P), demo (N,), t (N,).
    """
    lo, hi = np.asarray(stats.pos_min), np.asarray(stats.pos_max)
    out = {k: [] for k in ("obs", "pos", "rot", "grip", "demo", "t")}
    for i, d in enumerate(demos):
        oi, ai = chunk_index(len(d["obs"]))
        a = d["actions"][ai]
        out["obs"].append(d["obs"][oi] / np.asarray(stats.obs_scale))
        out["pos"].append(2.0 * (a[..., :3] - lo) / (hi - lo) - 1.0)
        out["rot"].append(Rotation.from_rotvec(a[..., 3:6].reshape(-1, 3)).as_matrix().reshape(a.shape[:2] + (3, 3)))
        out["grip"].append(a[..., 6])
        out["demo"].append(np.full(len(ai), i))
        out["t"].append(np.arange(len(ai)))
    out = {k: np.concatenate(v) for k, v in out.items()}
    for k in ("obs", "pos", "rot", "grip"):
        out[k] = out[k].astype(np.float32)
    return out
