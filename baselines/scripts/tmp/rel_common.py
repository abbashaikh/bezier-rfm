"""Relative-pose helpers shared by the DP-T, chunk-rfm and uniform-Bézier baselines: chunk tokens relative to the latest
achieved grip-site pose along table axes (docs/tool_hang/tmp/relative_baselines_plan.md §2)."""

import sys
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "tmp"))

from rel_bezier import Z_POS, Z_ROT, ref_pose_from_obs, to_relative_poses, to_world_poses, world_poses_to_actions  # noqa: E402,F401
from baselines.chunk_rfm import flow as chunk  # noqa: E402
from baselines.common import demos as cl  # noqa: E402
from baselines.dp_t import ddpm  # noqa: E402
from bezier_rfm.eval.metrics import jerk, tracking_gap  # noqa: E402
from bezier_rfm.manifolds import pose  # noqa: E402


class RelChunkStats(NamedTuple):
    """Scales fitted on all demos for the relative chunk-rfm and uniform-Bézier RFM."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_scale: jnp.ndarray  # (3,), m
    rot_scale: jnp.ndarray  # (), rad


class RelDPStats(NamedTuple):
    """Scales fitted on all demos for the relative DP-T."""

    obs_scale: jnp.ndarray  # (): max |obs| over all dims and steps
    pos_max_abs: jnp.ndarray  # (3,), m
    rot6d_min: jnp.ndarray  # (6,)
    rot6d_max: jnp.ndarray  # (6,)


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
        demos (list): Demo dicts from cl.load_demos.

    Returns:
        np.ndarray: Absolute actions, shape (N, T_P, 7), float64.
    """
    return np.concatenate([d["actions"][cl.chunk_index(len(d["obs"]))[1]] for d in demos]).astype(np.float64)


def load_rel_chunks(demos):
    """Cut all demos into raw DP-T chunks with tokens relative to the latest observed grip-site pose.

    Args:
        demos (list): Demo dicts from cl.load_demos.

    Returns:
        dict: Raw obs (N, T_O, 53), relative pos (N, T_P, 3) in m and rot (N, T_P, 3, 3), grip (N, T_P), demo (N,),
            t (N,), ref_pos (N, 3), ref_rot (N, 3, 3).
    """
    obs, demo, t = [], [], []
    for i, d in enumerate(demos):
        oi, _ = cl.chunk_index(len(d["obs"]))
        obs.append(d["obs"][oi])
        demo.append(np.full(len(oi), i))
        t.append(np.arange(len(oi)))
    a = chunk_actions_world(demos)
    rot = Rotation.from_rotvec(a[..., 3:6].reshape(-1, 3)).as_matrix().reshape(a.shape[:2] + (3, 3))
    w = {"obs": np.concatenate(obs), "pos": a[..., :3], "rot": rot, "grip": a[..., 6],
         "demo": np.concatenate(demo), "t": np.concatenate(t)}
    return to_relative(w)


def fit_rel_chunk_stats(obs, w):
    """Fit the obs scale and the zero-centered relative position and rotation scales over all tokens.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Relative windows from to_relative.

    Returns:
        RelChunkStats: Scales.
    """
    theta = Rotation.from_matrix(w["rot"].reshape(-1, 3, 3)).magnitude()
    return RelChunkStats(obs_scale=np.abs(np.concatenate(obs)).max(),
                         pos_scale=np.percentile(np.abs(w["pos"].reshape(-1, 3)), 99, axis=0) / Z_POS,
                         rot_scale=np.percentile(theta, 99) / Z_ROT)


def fit_rel_dp_stats(obs, w):
    """Fit the obs scale, the symmetric relative position range and the per-coordinate rot6d range over all tokens.

    Args:
        obs (list): Per demo, observations (L, 53).
        w (dict): Relative windows from to_relative.

    Returns:
        RelDPStats: Scales.
    """
    r6 = ddpm.encode_rot6d(w["rot"]).reshape(-1, 6)
    return RelDPStats(obs_scale=np.abs(np.concatenate(obs)).max(), pos_max_abs=np.abs(w["pos"].reshape(-1, 3)).max(0),
                      rot6d_min=r6.min(0), rot6d_max=r6.max(0))


def normalize_rel_chunk(w, stats):
    """Scale relative windows: obs by obs_scale, positions by pos_scale (no shift), rotations and gripper unscaled.

    Args:
        w (dict): Relative windows from to_relative.
        stats (RelChunkStats): Scales.

    Returns:
        dict: Same keys as w; obs, pos, rot, grip float32.
    """
    out = dict(w)
    out["obs"] = (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)
    out["pos"] = (w["pos"] / np.asarray(stats.pos_scale, np.float64)).astype(np.float32)
    out["rot"] = w["rot"].astype(np.float32)
    out["grip"] = np.asarray(w["grip"]).astype(np.float32)
    return out


def normalize_rel_dp(w, stats):
    """Build the 10-D DDPM targets [pos / pos_max_abs, min-max scaled rot6d, raw grip] and the scaled obs.

    Args:
        w (dict): Relative windows from load_rel_chunks.
        stats (RelDPStats): Scales.

    Returns:
        tuple: Targets (N, T_P, 10) and obs (N, T_O, 53), float32.
    """
    lo, hi = np.asarray(stats.rot6d_min, np.float64), np.asarray(stats.rot6d_max, np.float64)
    pos = w["pos"] / np.asarray(stats.pos_max_abs, np.float64)
    r6 = 2.0 * (ddpm.encode_rot6d(w["rot"]) - lo) / (hi - lo) - 1.0
    x = np.concatenate([pos, r6, np.asarray(w["grip"], np.float64)[..., None]], -1)
    return x.astype(np.float32), (w["obs"] / np.asarray(stats.obs_scale, np.float64)).astype(np.float32)


def decode_rel_dp(x, stats):
    """Map DDPM chunk vectors back to relative poses and raw gripper values.

    Args:
        x (np.ndarray): Chunk vectors, shape (n, T_P, 10).
        stats (RelDPStats): Scales.

    Returns:
        tuple: Relative positions (n, T_P, 3) in m, rotations (n, T_P, 3, 3) and gripper values (n, T_P), float64.
    """
    x = np.asarray(x, np.float64)
    lo, hi = np.asarray(stats.rot6d_min, np.float64), np.asarray(stats.rot6d_max, np.float64)
    r6 = (x[..., 3:9] + 1.0) / 2.0 * (hi - lo) + lo
    rot = np.asarray(ddpm.decode_rot6d(jnp.asarray(r6, jnp.float32)), np.float64)
    return x[..., :3] * np.asarray(stats.pos_max_abs, np.float64), rot, x[..., 9]


def dp_actions(x, ref_obs, stats):
    """Convert relative DDPM chunk vectors to absolute OSC_POSE actions.

    Args:
        x (np.ndarray): Chunk vectors, shape (n, T_P, 10).
        ref_obs (np.ndarray): Latest raw observation frame of each chunk, shape (n, 53).
        stats (RelDPStats): Scales.

    Returns:
        np.ndarray: Actions, shape (n, T_P, 7).
    """
    pos, rot, grip = decode_rel_dp(x, stats)
    ref_pos, ref_rot = ref_pose_from_obs(ref_obs)
    pos, rot = to_world_poses(pos, rot, ref_pos, ref_rot)
    return world_poses_to_actions(pos, rot, grip)


def sample_prior_chunk(key, n, t_p, rot_scale):
    """Draw localized prior chunks: N(0, I) positions and gripper values, rotations Exp(rot_scale eps).

    Args:
        key (jax.Array): PRNG key.
        n (int): Number of chunks.
        t_p (int): Tokens per chunk.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        chunk.ChunkState: Prior chunks.
    """
    kp, kr, kg = jax.random.split(key, 3)
    rot = pose.rot_exp(rot_scale * jax.random.normal(kr, (n, t_p, 3)))
    return chunk.ChunkState(jax.random.normal(kp, (n, t_p, 3)), rot, jax.random.normal(kg, (n, t_p)))


def geodesic_chunk(x0, x1, t, rot_scale):
    """Return x_t on the geodesic from x0 to x1 and its velocity with the rotation part divided by rot_scale.

    Args:
        x0 (chunk.ChunkState): Prior chunks.
        x1 (chunk.ChunkState): Target chunks.
        t (jnp.ndarray): Flow times in [0, 1], shape (n,).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        tuple: x_t (chunk.ChunkState) and velocity [v_p, omega_body / s_r, v_g], shape (n, T, 7).
    """
    xt, u = chunk.geodesic(x0, x1, t)
    return xt, u.at[..., 3:6].divide(rot_scale)


def _physical(model, rot_scale):
    # The model predicts omega / s_r; this wrapper returns omega in rad, as chunk.loss and chunk.sample expect.
    return lambda tok, obs, t: model(tok, obs, t).at[..., 3:6].multiply(rot_scale)


def loss_chunk(model, x0, x1, t, obs, rot_scale):
    """Compute the per-chunk MSE of each tangent term on the rot-scaled target and the physical rotation angles.

    Args:
        model (callable): model(tokens (n, T, 10), obs (n, 2, D), t (n,)) -> velocities (n, T, 7), rotation part / s_r.
        x0 (chunk.ChunkState): Prior chunks.
        x1 (chunk.ChunkState): Target chunks.
        t (jnp.ndarray): Flow times, shape (n,).
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        tuple: Term MSEs (n, 3) in chunk.TERMS order and angles |omega| in rad (n, T).
    """
    terms, theta = chunk.loss(_physical(model, rot_scale), x0, x1, t, obs)
    # (s m - omega)^2 = s^2 (m - omega / s)^2, so dividing the physical rotation MSE by s^2 gives the scaled-target MSE.
    return terms.at[:, 1].divide(rot_scale ** 2), theta


def sample_chunk(model, x0, obs, nfe, rot_scale):
    """Integrate the flow from t = 0 to 1, multiplying the predicted rotation velocity by rot_scale.

    Args:
        model (callable): Velocity model (see loss_chunk).
        x0 (chunk.ChunkState): Prior chunks.
        obs (jnp.ndarray): Normalized observations, shape (n, 2, D).
        nfe (int): Number of steps.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        chunk.ChunkState: Samples at t = 1.
    """
    return chunk.sample(_physical(model, rot_scale), x0, obs, nfe)


def _pose_gap(a, b):
    """Return the position gap in mm and the rotation gap in deg between two actions (7,)."""
    rot = (Rotation.from_rotvec(a[3:6]).inv() * Rotation.from_rotvec(b[3:6])).magnitude()
    return 1e3 * np.linalg.norm(a[:3] - b[:3]), np.degrees(rot)


def chunk_c0(chunks):
    """Measure same-step pose jumps between consecutive dense chunks (token j of a call at step k is for step k - 1 + j).

    Args:
        chunks (list): Per call, absolute actions (T_P, 7), in call order.

    Returns:
        np.ndarray: Per boundary [c0 pos mm, c0 rot deg, c0start pos mm, c0start rot deg], shape (calls - 1, 4).
    """
    out = []
    for a0, a1 in zip(chunks[:-1], chunks[1:]):
        # c0: old continuation a0[9] vs new first executed a1[1] (step k + 8); c0start: old last executed a0[8] vs new
        # start token a1[0] (step k + 7), as the spline c0 (q3 of the old chunk vs q0 of the new one).
        out.append([*_pose_gap(a0[9], a1[1]), *_pose_gap(a0[8], a1[0])])
    return np.array(out).reshape(-1, 4)


def chunk_diagnostics(jobs, results, log):
    """Summarize tracking gap, cross-chunk c0 and jerk of dense-chunk rollouts.

    Args:
        jobs (list): Episode dicts with demo.
        results (list): Rollout results, in job order.
        log (dict): Per call absolute actions (T_P, 7) keyed by (demo, call).

    Returns:
        tuple: Scalar results (dict) and per-episode results (list of dict).
    """
    gaps = [tracking_gap(r) for r in results]
    cont = [chunk_c0([log[(j["demo"], c)] for c in range(r["calls"])]) for j, r in zip(jobs, results)]
    jerks = [jerk(r["actions"]) for r in results]
    c = np.concatenate(cont)
    lin, ang = np.concatenate([j[0] for j in jerks]), np.concatenate([j[1] for j in jerks])
    out = {
        "rollout/gap_pos_mm_mean": float(np.mean([g[0].mean() for g in gaps])),
        "rollout/gap_pos_mm_max": float(max(g[0].max() for g in gaps)),
        "rollout/gap_rot_deg_mean": float(np.mean([g[1].mean() for g in gaps])),
        "rollout/gap_rot_deg_max": float(max(g[1].max() for g in gaps)),
        "rollout/jerk_pos_p95": float(np.percentile(lin, 95)),
        "rollout/jerk_rot_p95": float(np.percentile(ang, 95)),
    }
    for i, name in enumerate(("c0_pos_mm", "c0_rot_deg", "c0start_pos_mm", "c0start_rot_deg")):
        out[f"rollout/{name}_mean"] = float(c[:, i].mean()) if len(c) else 0.0
        out[f"rollout/{name}_p95"] = float(np.percentile(c[:, i], 95)) if len(c) else 0.0
    eps = [{"gap_pos_mm_max": float(g[0].max()), "gap_rot_deg_max": float(g[1].max()),
            "c0_pos_mm_max": float(k[:, 0].max()) if len(k) else 0.0,
            "jerk_pos_p95": float(np.percentile(jk[0], 95)), "jerk_rot_p95": float(np.percentile(jk[1], 95))}
           for g, k, jk in zip(gaps, cont, jerks)]
    return out, eps
