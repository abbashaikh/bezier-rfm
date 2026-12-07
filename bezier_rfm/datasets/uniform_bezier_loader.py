"""H52 uniform 0.15 s Bézier chunk data: 9 control tokens per anchor from 3 shifted grid fits (docs/tool_hang/uniform_bezier_rfm_plan.md §4)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from bezier_rfm.datasets.windows import OBS_KEYS
from bezier_rfm.fitting import bezier, gripper
from bezier_rfm.flow_matching.chunk import ChunkStats

T_O, T_P = 2, 9
H = 0.15
STRIDE = 3  # 20 Hz steps per segment
GRIDS = 3
N_SEG = 3  # executed segments per chunk
STEP_T = 0.05 * np.arange(1, STRIDE * N_SEG + 1)  # decoded times from knot j, s
FIT_KEYS = ("q_pos", "q_rot", "H_pos", "H_rot", "grip_g", "grip_G")


def load_obs(path, demo_ids):
    """Read the observations of the given demos.

    Args:
        path (str): RoboMimic HDF5 file.
        demo_ids (list): Demo indices.

    Returns:
        list: Per demo, observations (L, 53), float64.
    """
    with h5py.File(path, "r") as f:
        data = f["data"]
        return [np.concatenate([data[f"demo_{i}"]["obs"][k][()] for k in OBS_KEYS], 1).astype(np.float64) for i in demo_ids]


def load_fits(fits_dir, demo_ids):
    """Read the controls of the 3 grid fits of each demo.

    Args:
        fits_dir (Path): Directory of demo_<i>_g<g>.hdf5 files.
        demo_ids (list): Demo indices.

    Returns:
        list: Per demo, a list of GRIDS dicts keyed by FIT_KEYS, float64.
    """
    fits = []
    for i in demo_ids:
        grids = []
        for g in range(GRIDS):
            with h5py.File(fits_dir / f"demo_{i}_g{g}.hdf5", "r") as f:
                if not np.allclose(f["h"][()], H) or not np.isclose(f.attrs["t0"], 0.05 * g):
                    raise ValueError(f"demo_{i}_g{g}: not a uniform {H} s grid with t0 = {0.05 * g} s")
                grids.append({k: f[k][()].astype(np.float64) for k in FIT_KEYS})
        fits.append(grids)
    return fits


def make_windows(obs, fits, demo_ids):
    """Cut every anchor t = 0 .. L - 2 into a 9-token control window, unnormalized.

    Args:
        obs (list): Per demo, observations (L, 53).
        fits (list): Grid fits from load_fits, same order as obs.
        demo_ids (list): Demo indices, same order as obs.

    Returns:
        dict: obs (N, T_O, 53), pos (N, T_P, 3) in m, rot (N, T_P, 3, 3), grip (N, T_P), demo (N,), t (N,).
    """
    out = {k: [] for k in ("obs", "pos", "rot", "grip", "demo", "t")}
    for o, grids, d in zip(obs, fits, demo_ids):
        n = len(o) - 1
        t = np.arange(n)
        pos, rot, grip = np.zeros((n, T_P, 3)), np.zeros((n, T_P, 3, 3)), np.zeros((n, T_P))
        for g, fit in enumerate(grids):
            # Knot j of grid g is at 20 Hz step g + 3 j, so anchor t uses grid t % 3 and knot t // 3.
            sel = t[t % GRIDS == g]
            idx = (sel // STRIDE)[:, None] + np.arange(N_SEG + 1)
            if idx.max() >= len(fit["q_pos"]):
                raise ValueError(f"demo_{d}_g{g}: window needs knot {idx.max()}, fit has {len(fit['q_pos'])}")
            q_p, h_p, q_r, h_r = fit["q_pos"][idx], fit["H_pos"][idx], fit["q_rot"][idx], fit["H_rot"][idx]
            q_g, h_g = fit["grip_g"][idx], fit["grip_G"][idx]
            # Incoming handle H2[-1]: reflection of H1[j] across q[j]; Exp(-Log(A)) = A^T, so R = q H^T q.
            h2_r = q_r[:, 0] @ np.swapaxes(h_r[:, 0], -1, -2) @ q_r[:, 0]
            pos[sel] = np.concatenate([(2 * q_p[:, 0] - h_p[:, 0])[:, None], np.stack([q_p, h_p], 2).reshape(-1, 8, 3)], 1)
            rot[sel] = np.concatenate([h2_r[:, None], np.stack([q_r, h_r], 2).reshape(-1, 8, 3, 3)], 1)
            grip[sel] = np.concatenate([(2 * q_g[:, 0] - h_g[:, 0])[:, None], np.stack([q_g, h_g], 2).reshape(-1, 8)], 1)
        out["obs"].append(o[np.stack([np.maximum(t - 1, 0), t], 1)])
        out["pos"].append(pos)
        out["rot"].append(rot)
        out["grip"].append(grip)
        out["demo"].append(np.full(n, d))
        out["t"].append(t)
    return {k: np.concatenate(v) for k, v in out.items()}


def fit_stats(obs, w):
    """Fit DP's low-dim scales: one global obs scale, and the range of all control positions.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Windows from make_windows.

    Returns:
        ChunkStats: Scales.
    """
    pos = w["pos"].reshape(-1, 3)
    return ChunkStats(obs_scale=np.abs(np.concatenate(obs)).max(), pos_min=pos.min(0), pos_max=pos.max(0))


def normalize(w, stats):
    """Scale windows as the H50 chunks: obs by obs_scale, positions to [-1, 1], gripper unscaled.

    Args:
        w (dict): Windows from make_windows.
        stats (ChunkStats): Scales.

    Returns:
        dict: Same keys as w; obs, pos, rot, grip float32.
    """
    lo, hi = np.asarray(stats.pos_min, np.float64), np.asarray(stats.pos_max, np.float64)
    out = dict(w)
    out["obs"] = (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)
    out["pos"] = (2.0 * (w["pos"] - lo) / (hi - lo) - 1.0).astype(np.float32)
    out["rot"] = w["rot"].astype(np.float32)
    out["grip"] = w["grip"].astype(np.float32)
    return out


def decode_steps(pos, rot):
    """Decode the 3 executed segments of each window at t + 0.05 .. t + 0.45 s.

    Args:
        pos (jnp.ndarray): Token positions, shape (n, T_P, 3).
        rot (jnp.ndarray): Token rotations, shape (n, T_P, 3, 3).

    Returns:
        tuple: Positions (n, 9, 3) and rotations (n, 9, 3, 3).
    """
    h, t = jnp.full(N_SEG, H), jnp.asarray(STEP_T)

    def one(p, r):
        # Token 0 (H2[-1]) is not used; H1[3] sets the incoming handle of segment 2 by reflection (rho = 1).
        return bezier.decode(bezier.Controls(p[1::2], r[1::2], p[2::2], r[2::2]), h, t)

    return jax.vmap(one)(pos, rot)


def decode_grip(grip):
    """Decode the gripper channel of each window at t + 0.05 .. t + 0.45 s.

    Args:
        grip (np.ndarray): Gripper tokens, shape (n, T_P).

    Returns:
        np.ndarray: Gripper values, shape (n, 9).
    """
    return np.stack([gripper.decode(c[1::2], c[2::2], np.full(N_SEG, H), STEP_T) for c in np.asarray(grip)])
