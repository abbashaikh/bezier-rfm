"""H59: Open-loop action prediction error by Tool Hang phase and end-effector speed across policies.

Evaluates dp-t (DDIM-10), chunk-rfm (NFE 10), nonuniform-bezier (NFE 10), and the s_h010_c1.8 spline fit
on all timesteps of the validation demos and a set of training demos, then saves metrics and matplotlib plots.

Run from the repo root:
    uv run python scripts/phase_sample_error.py
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nonuniform_bezier as enb
from sample_error import EXEC, errors

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets import uniform_bezier_loader as ub
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.datasets.robomimic import load_demo_model, make_env
from bezier_rfm.datasets.windows import OBS_KEYS
from bezier_rfm.diffusion import ddpm
from bezier_rfm.flow_matching import chunk
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params

STAGE_NAMES = ("grasp frame", "assemble frame", "grasp tool", "hang tool")
DT = 0.05
HORIZON = 8


def label_demo_phases(source_path, demos_path, demo_ids):
    """Label each timestep of the selected demos with its active Tool Hang stage (0..4).

    Args:
        source_path (Path): HDF5 file with MuJoCo states and XML models (low_dim_v15.hdf5).
        demos_path (Path): HDF5 file with env_args (low_dim_abs.hdf5).
        demo_ids (list): Demo integer indices to label.

    Returns:
        dict: Map from demo_id (int) to stage array of shape (L - 1,), values in 0..4 (4 = post-hang).
    """
    with h5py.File(demos_path, "r") as d:
        env_args = json.loads(d["data"].attrs["env_args"])
    env = make_env(env_args, OBS_KEYS)
    base = env.env
    gripper = base.robots[0].gripper
    out = {}
    with h5py.File(source_path, "r") as src:
        data = src["data"]
        for did in demo_ids:
            grp = data[f"demo_{did}"]
            load_demo_model(env, grp)
            states = grp["states"][()]
            n = len(states) - 1
            flags = np.zeros((n, 4), dtype=bool)
            for t in range(n):
                base.sim.set_state_from_flattened(states[t])
                base.sim.forward()
                flags[t] = (
                    base._check_grasp(gripper, base.frame),
                    base._check_frame_assembled(),
                    base._check_grasp(gripper, base.tool),
                    base._check_tool_on_frame(),
                )
            cum = np.maximum.accumulate(flags, axis=0)
            out[did] = cum.sum(axis=1).astype(np.int32)
    env.env.close()
    return out


def demo_speeds(actions):
    """Compute per-step end-effector linear (mm/s) and angular (deg/s) speeds from demo actions.

    Args:
        actions (np.ndarray): Demo actions [pos, rotvec, grip], shape (L, 7).

    Returns:
        tuple: Linear speed (mm/s) and angular speed (deg/s), each shape (L - 1,).
    """
    dp = np.linalg.norm(np.diff(actions[:, :3], axis=0), axis=-1)
    r0 = Rotation.from_rotvec(actions[:-1, 3:6])
    r1 = Rotation.from_rotvec(actions[1:, 3:6])
    dr = np.degrees((r0.inv() * r1).magnitude())
    return 1e3 * dp / DT, dr / DT


def masked_mean(arr, valid):
    """Compute row-wise mean over valid horizon steps.

    Args:
        arr (np.ndarray): Per-step values, shape (..., H).
        valid (np.ndarray): Boolean mask of valid steps, shape (..., H).

    Returns:
        np.ndarray: Mean over valid steps per row, shape (...).
    """
    denom = np.maximum(valid.sum(axis=-1), 1)
    return (arr * valid).sum(axis=-1) / denom


def draw_spread(pred, valid, draws):
    """Compute mean pairwise position (mm), rotation (deg), and gripper spread across draws.

    Args:
        pred (np.ndarray): Predicted actions, shape (N * draws, H, 7).
        valid (np.ndarray): Boolean validity mask, shape (N * draws, H).
        draws (int): Number of draws per state.

    Returns:
        tuple: Mean spread over valid steps for pos (mm), rot (deg), grip, each shape (N,).
    """
    p = pred.reshape(-1, draws, HORIZON, 7)
    v = valid.reshape(-1, draws, HORIZON)
    pairs = [(a, b) for a in range(draws) for b in range(a + 1, draws)]
    sp, sr, sg = [], [], []
    for a, b in pairs:
        pos, rot, grip = errors(p[:, a], p[:, b])
        m = v[:, a] & v[:, b]
        sp.append(masked_mean(pos, m))
        sr.append(masked_mean(rot, m))
        sg.append(masked_mean(grip, m))
    return np.mean(sp, axis=0), np.mean(sr, axis=0), np.mean(sg, axis=0)


def eval_chunk_model(run_dir, step, ch_obs, true_exec, draws, batch, is_ddpm=False, ddim_steps=10, nfe=10):
    """Sample a chunk policy (dp-t or chunk-rfm) on all selected states and compute action errors.

    Args:
        run_dir (Path): Checkpoint directory.
        step (int): Checkpoint step number.
        ch_obs (np.ndarray): Unnormalized observation windows, shape (N, 2, 53).
        true_exec (np.ndarray): Ground-truth future actions for steps 0..7, shape (N, 8, 7).
        draws (int): Number of stochastic draws per state.
        batch (int): Inference batch size.
        is_ddpm (bool): True for DDPM/DDIM policy, False for RFM chunk policy.
        ddim_steps (int): DDIM steps when is_ddpm is True.
        nfe (int): Euler steps when is_ddpm is False.

    Returns:
        dict: Per-state errors (pos, rot, grip) of shape (N, 8), valid mask (N, 8), and spreads (N,).
    """
    cfg = json.loads((run_dir / "config.json").read_text())
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    obs_norm = (ch_obs / np.asarray(stats.obs_scale, np.float32)).astype(np.float32)

    if is_ddpm:
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_out=10, dropout=cfg["dropout"], time_emb="dp")
        sched = ddpm.make_schedule(cfg["num_train_timesteps"])
        run_fn = jax.jit(lambda m, o, k: ddpm.sample(m, sched, k, o, ddim_steps))
        decode_fn = lambda x: ddpm.to_actions(x, stats)[:, EXEC]
    else:
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
        run_fn = jax.jit(lambda m, o, k: chunk.sample(m, chunk.sample_prior(k, o.shape[0]), o, nfe))
        decode_fn = lambda x: chunk.to_actions(x, stats)[:, EXEC]

    load_params(model, run_dir / f"ema_{step:07d}.pkl")
    model.eval()

    n = len(obs_norm)
    obs_rep = np.repeat(obs_norm, draws, axis=0)
    key = jax.random.PRNGKey(0)
    preds = []
    for b in range(0, len(obs_rep), batch):
        key, sub = jax.random.split(key)
        preds.append(decode_fn(jax.device_get(run_fn(model, obs_rep[b : b + batch], sub))))
    pred = np.concatenate(preds, axis=0)

    true_rep = np.repeat(true_exec, draws, axis=0)
    pos, rot, grip = errors(pred, true_rep)
    valid = np.ones((len(pred), HORIZON), dtype=bool)
    sp, sr, sg = draw_spread(pred, valid, draws)

    return {
        "pos": pos.reshape(n, draws, HORIZON).mean(axis=1),
        "rot": rot.reshape(n, draws, HORIZON).mean(axis=1),
        "grip": grip.reshape(n, draws, HORIZON).mean(axis=1),
        "valid": np.ones((n, HORIZON), dtype=bool),
        "spread_pos": sp,
        "spread_rot": sr,
        "spread_grip": sg,
    }


def eval_uniform_model(run_dir, step, ch_obs, true_exec, draws, batch, nfe=10):
    """Sample uniform-bezier on all selected states and compute action errors on steps 0..7.

    Args:
        run_dir (Path): Checkpoint directory.
        step (int): Checkpoint step number.
        ch_obs (np.ndarray): Unnormalized observation windows, shape (N, 2, 53).
        true_exec (np.ndarray): Ground-truth future actions for steps 0..7, shape (N, 8, 7).
        draws (int): Number of stochastic draws per state.
        batch (int): Inference batch size.
        nfe (int): Euler integration steps.

    Returns:
        dict: Per-state errors (pos, rot, grip) of shape (N, 8), valid mask (N, 8), and spreads (N,).
    """
    cfg = json.loads((run_dir / "config.json").read_text())
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    obs_norm = (ch_obs / np.asarray(stats.obs_scale, np.float32)).astype(np.float32)

    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), t_p=ub.T_P, dropout=cfg["dropout"])
    load_params(model, run_dir / f"ema_{step:07d}.pkl")
    model.eval()

    @jax.jit
    def run_fn(m, o, k):
        x = chunk.sample(m, chunk.sample_prior(k, o.shape[0], ub.T_P), o, nfe)
        return x, ub.decode_steps(x.pos, x.rot)

    n = len(obs_norm)
    obs_rep = np.repeat(obs_norm, draws, axis=0)
    key = jax.random.PRNGKey(0)
    preds = []
    for b in range(0, len(obs_rep), batch):
        key, sub = jax.random.split(key)
        x, (p, r) = jax.device_get(run_fn(model, obs_rep[b : b + batch], sub))
        act = chunk.to_actions(chunk.ChunkState(p, r, ub.decode_grip(x.grip)), stats)[:, :HORIZON]
        preds.append(act)
    pred = np.concatenate(preds, axis=0)

    true_rep = np.repeat(true_exec, draws, axis=0)
    pos, rot, grip = errors(pred, true_rep)
    valid = np.ones((len(pred), HORIZON), dtype=bool)
    sp, sr, sg = draw_spread(pred, valid, draws)

    return {
        "pos": pos.reshape(n, draws, HORIZON).mean(axis=1),
        "rot": rot.reshape(n, draws, HORIZON).mean(axis=1),
        "grip": grip.reshape(n, draws, HORIZON).mean(axis=1),
        "valid": np.ones((n, HORIZON), dtype=bool),
        "spread_pos": sp,
        "spread_rot": sr,
        "spread_grip": sg,
    }


def decode_nub_batch(pos, rot, grip, tau, stats):
    """Decode non-uniform Bézier tokens onto steps 0..7 and return actions, validity mask, durations, and n_plan.

    Args:
        pos (np.ndarray): Normalized positions, shape (B, 10, 3).
        rot (np.ndarray): Rotation matrices, shape (B, 10, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (B, 10).
        tau (np.ndarray): Relative knot/handle times in s, shape (B, 10).
        stats (NonUniformStats): Normalization scales.

    Returns:
        tuple: Actions (B, 8, 7), valid mask (B, 8), durations h (B, 4), planned steps n_plan (B,).
    """
    tau0, h, n_plan, _ = nb.plan_steps(tau)
    p, r = jax.device_get(enb.decode_jit(jnp.asarray(pos, jnp.float32), jnp.asarray(rot, jnp.float32), h, tau0))
    g = nb.decode_grip(grip, h, tau0)
    act = chunk.to_actions(chunk.ChunkState(p[:, :HORIZON], r[:, :HORIZON], np.where(g[:, :HORIZON] > 0.0, 1.0, -1.0)), stats)
    valid = np.arange(HORIZON)[None, :] < n_plan[:, None]
    return act, valid, h, n_plan


def eval_nonuniform_model(run_dir, step, ch_obs, obs_list, demo_ids, demo_row_slices, true_exec, draws, batch, nfe=10):
    """Sample nonuniform-bezier on all states and evaluate the ground-truth spline fit where local fit files exist.

    Args:
        run_dir (Path): Checkpoint directory.
        step (int): Checkpoint step number.
        ch_obs (np.ndarray): Unnormalized observation windows, shape (N, 2, 53).
        obs_list (list): Per-demo observation arrays (L, 53) in demo_ids order.
        demo_ids (list): Selected demo indices.
        demo_row_slices (dict): Map from demo_id to slice into the concatenated state arrays.
        true_exec (np.ndarray): Ground-truth future actions for steps 0..7, shape (N, 8, 7).
        draws (int): Number of stochastic draws per state.
        batch (int): Inference batch size.
        nfe (int): Euler integration steps.

    Returns:
        tuple: Policy result dict and spline-fit floor result dict (NaN where local fit file is absent).
    """
    cfg = json.loads((run_dir / "config.json").read_text())
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=nub.NonUniformStats)
    fits_dir = Path(cfg["fits_dir"])
    obs_norm = (ch_obs / np.asarray(stats.obs_scale, np.float32)).astype(np.float32)

    # Learned policy sampling (needs only obs, no local fit files).
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_in=11, tok_out=8, t_p=cfg["t_p"], dropout=cfg["dropout"])
    load_params(model, run_dir / f"ema_{step:07d}.pkl")
    model.eval()
    run_fn = jax.jit(lambda m, o, k: nub.sample(m, nub.sample_prior(k, o.shape[0]), o, nfe))

    n = len(obs_norm)
    obs_rep = np.repeat(obs_norm, draws, axis=0)
    key = jax.random.PRNGKey(0)
    acts, valids, hs, nplans, taus = [], [], [], [], []
    for b in range(0, len(obs_rep), batch):
        key, sub = jax.random.split(key)
        x = jax.device_get(run_fn(model, obs_rep[b : b + batch], sub))
        tau_s = nb.unnormalize_tau(x.tau, stats)
        act, val, h, npl = decode_nub_batch(x.pos, x.rot, x.grip, tau_s, stats)
        acts.append(act)
        valids.append(val)
        hs.append(h)
        nplans.append(npl)
        taus.append(tau_s)

    pred = np.concatenate(acts, axis=0)
    valid = np.concatenate(valids, axis=0)
    h_pred = np.concatenate(hs, axis=0)
    nplan_pred = np.concatenate(nplans, axis=0)
    tau_pred = np.concatenate(taus, axis=0)

    true_rep = np.repeat(true_exec, draws, axis=0)
    pos, rot, grip = errors(pred, true_rep)
    sp, sr, sg = draw_spread(pred, valid, draws)

    pos_d = pos.reshape(n, draws, HORIZON)
    rot_d = rot.reshape(n, draws, HORIZON)
    grip_d = grip.reshape(n, draws, HORIZON)
    val_d = valid.reshape(n, draws, HORIZON)
    cnt = np.maximum(val_d.sum(axis=1), 1)
    any_val = val_d.any(axis=1)

    exec_pos = masked_mean(pos, valid).reshape(n, draws).mean(axis=1)
    exec_rot = masked_mean(rot, valid).reshape(n, draws).mean(axis=1)
    exec_grip = masked_mean(grip, valid).reshape(n, draws).mean(axis=1)

    # Ground-truth spline fit floor and timing errors on demos whose fit files exist locally.
    fit_pos = np.full((n, HORIZON), np.nan)
    fit_rot = np.full((n, HORIZON), np.nan)
    fit_grip = np.full((n, HORIZON), np.nan)
    fit_valid = np.zeros((n, HORIZON), dtype=bool)
    fit_exec_pos = np.full(n, np.nan)
    fit_exec_rot = np.full(n, np.nan)
    fit_exec_grip = np.full(n, np.nan)
    fit_nplan = np.full(n, np.nan)
    h0_rel = np.full(n, np.nan)
    h_rel = np.full(n, np.nan)
    tau_mae = np.full(n, np.nan)

    avail = [(obs, did) for obs, did in zip(obs_list, demo_ids) if (fits_dir / f"demo_{did}_g0.hdf5").exists()]
    if avail:
        avail_obs = [a[0] for a in avail]
        avail_ids = [a[1] for a in avail]
        print(f"  Computing s_h010_c1.8 fit floor on locally available demos: {avail_ids}", flush=True)
        fits = nb.load_fits(fits_dir, avail_ids)
        w_raw = nb.make_windows(avail_obs, fits, avail_ids)
        w_norm = nb.normalize(w_raw, stats)
        gt_act, gt_valid, gt_h, gt_nplan = decode_nub_batch(w_norm["pos"], w_norm["rot"], w_norm["grip"], w_raw["tau"], stats)
        h_pred_r = h_pred.reshape(n, draws, 4)
        tau_pred_r = tau_pred.reshape(n, draws, 10)
        offset = 0
        for did in avail_ids:
            sl = demo_row_slices[did]
            m_len = sl.stop - sl.start
            loc = slice(offset, offset + m_len)
            gp, gr, gg = errors(gt_act[loc], true_exec[sl])
            gv = gt_valid[loc]
            fit_pos[sl], fit_rot[sl], fit_grip[sl], fit_valid[sl] = gp, gr, gg, gv
            fit_exec_pos[sl] = masked_mean(gp, gv)
            fit_exec_rot[sl] = masked_mean(gr, gv)
            fit_exec_grip[sl] = masked_mean(gg, gv)
            fit_nplan[sl] = gt_nplan[loc]
            gh = gt_h[loc][:, None, :]
            gt_t = w_raw["tau"][loc][:, None, :]
            h0_rel[sl] = (np.abs(h_pred_r[sl, :, 0] - gh[:, :, 0]) / gh[:, :, 0]).mean(axis=1)
            h_rel[sl] = (np.abs(h_pred_r[sl] - gh) / gh).mean(axis=(1, 2))
            tau_mae[sl] = np.abs(tau_pred_r[sl] - gt_t).mean(axis=(1, 2))
            offset += m_len

    fit_res = {
        "pos": fit_pos,
        "rot": fit_rot,
        "grip": fit_grip,
        "valid": fit_valid,
        "exec_pos": fit_exec_pos,
        "exec_rot": fit_exec_rot,
        "exec_grip": fit_exec_grip,
        "n_plan": fit_nplan,
    }
    pol_res = {
        "pos": (pos_d * val_d).sum(axis=1) / cnt,
        "rot": (rot_d * val_d).sum(axis=1) / cnt,
        "grip": (grip_d * val_d).sum(axis=1) / cnt,
        "valid": any_val,
        "exec_pos": exec_pos,
        "exec_rot": exec_rot,
        "exec_grip": exec_grip,
        "spread_pos": sp,
        "spread_rot": sr,
        "spread_grip": sg,
        "h0_rel_err": h0_rel,
        "h_rel_err": h_rel,
        "tau_mae_s": tau_mae,
        "n_plan": nplan_pred.reshape(n, draws).mean(axis=1),
    }
    return pol_res, fit_res


def state_exec_error(res, key):
    """Return per-state scalar error over executed steps.

    Args:
        res (dict): Model result dict.
        key (str): One of 'pos', 'rot', 'grip'.

    Returns:
        np.ndarray: Scalar error per state, shape (N,).
    """
    exec_key = f"exec_{key}"
    if exec_key in res:
        return res[exec_key]
    return masked_mean(res[key], res["valid"])


def make_plots(results, stages, is_val, lin_speed, out_dir):
    """Generate the three diagnostic matplotlib figures for H59.

    Args:
        results (dict): Map from model label to result dict.
        stages (np.ndarray): Tool Hang stage per state, shape (N,).
        is_val (np.ndarray): Validation split mask, shape (N,).
        lin_speed (np.ndarray): End-effector linear speed in mm/s, shape (N,).
        out_dir (Path): Directory for output PNGs.
    """
    models = [m for m in ("dp-t", "chunk-rfm", "uniform-bezier", "nonuniform-bezier", "s_h010_c1.8 fit") if m in results]
    colors = {
        "dp-t": "#1f77b4",
        "chunk-rfm": "#ff7f0e",
        "uniform-bezier": "#2ca02c",
        "nonuniform-bezier": "#d62728",
        "s_h010_c1.8 fit": "#7f7f7f",
    }

    # Figure 1: Error by Tool Hang phase (val and train).
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    x = np.arange(len(STAGE_NAMES))
    w = 0.8 / len(models)
    metrics = [("pos", "Position error (mm)"), ("rot", "Rotation error (deg)"), ("grip", "Gripper sign error")]
    for row, (split_name, smask) in enumerate((("Val (4 demos)", is_val), ("Train (10 demos)", ~is_val))):
        for col, (mkey, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for mi, mname in enumerate(models):
                vals = state_exec_error(results[mname], mkey)
                means = [np.nanmean(vals[smask & (stages == s)]) for s in range(4)]
                meds = [np.nanmedian(vals[smask & (stages == s)]) for s in range(4)]
                offset = (mi - 0.5 * (len(models) - 1)) * w
                ax.bar(x + offset, means, width=w, color=colors[mname], alpha=0.85, label=mname if row == 0 and col == 0 else None)
                if mkey != "grip":
                    ax.scatter(x + offset, meds, color="black", s=16, zorder=4, marker="_")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{split_name} — {ylabel}")
            ax.grid(axis="y", alpha=0.3)
            if row == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(STAGE_NAMES, rotation=15)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Open-loop executed-horizon error by Tool Hang phase (bars = mean, ticks = median)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_phase_errors.png", dpi=150)
    plt.close(fig)

    # Figure 2: Error vs speed (val) and multi-draw spread by phase (val).
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    val_spd = lin_speed[is_val]
    edges = np.quantile(val_spd, np.linspace(0, 1, 7))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    centers = 0.5 * (edges[:-1] + edges[1:])
    for col, (mkey, ylabel) in enumerate((("pos", "Val position error (mm)"), ("rot", "Val rotation error (deg)"))):
        ax = axes[0, col]
        for mname in models:
            vals = state_exec_error(results[mname], mkey)[is_val]
            binned = [np.nanmean(vals[(val_spd >= edges[i]) & (val_spd < edges[i + 1])]) for i in range(len(centers))]
            ax.plot(centers, binned, marker="o", color=colors[mname], label=mname)
        ax.set_xlabel("End-effector linear speed (mm/s, 6 quantile bins)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs. speed")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=9)

    pol_models = [m for m in ("dp-t", "chunk-rfm", "uniform-bezier", "nonuniform-bezier") if m in results]
    w3 = 0.8 / len(pol_models)
    for col, (skey, ylabel) in enumerate((("spread_pos", "Val draw spread pos (mm)"), ("spread_rot", "Val draw spread rot (deg)"))):
        ax = axes[1, col]
        for mi, mname in enumerate(pol_models):
            vals = results[mname][skey]
            means = [vals[is_val & (stages == s)].mean() for s in range(4)]
            ax.bar(x + (mi - 0.5 * (len(pol_models) - 1)) * w3, means, width=w3, color=colors[mname], alpha=0.85, label=mname)
        ax.set_xticks(x)
        ax.set_xticklabels(STAGE_NAMES, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by phase")
        ax.grid(axis="y", alpha=0.3)
    axes[1, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Speed dependence and sampling spread on validation demos", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_speed_and_spread.png", dpi=150)
    plt.close(fig)

    # Figure 3: Horizon step curves (assemble vs grasp) and nonuniform-bezier timing by phase.
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    steps = np.arange(1, HORIZON + 1)
    for col, (mkey, ylabel) in enumerate((("pos", "Val pos error (mm)"), ("rot", "Val rot error (deg)"))):
        ax = axes[0, col]
        for mname in models:
            for st_idx, ls in ((1, "-"), (0, "--")):
                m = is_val & (stages == st_idx)
                vals = results[mname][mkey][m]
                val_m = results[mname]["valid"][m]
                curve = [(np.nanmean(vals[val_m[:, k], k]) if val_m[:, k].any() else np.nan) for k in range(HORIZON)]
                lbl = f"{mname} ({STAGE_NAMES[st_idx]})" if col == 0 else None
                ax.plot(steps, curve, linestyle=ls, marker="o", markersize=4, color=colors[mname], label=lbl)
        ax.set_xlabel("Future step k (20 Hz)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} over horizon (solid=assemble, dashed=grasp)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)

    nub_res = results["nonuniform-bezier"]
    fit_res = results["s_h010_c1.8 fit"]
    ax = axes[1, 0]
    for si, (sname, smask, colr) in enumerate((("Val", is_val, "#d62728"), ("Train", ~is_val, "#ff9896"))):
        h0_vals = [np.nanmean(nub_res["h0_rel_err"][smask & (stages == s)]) for s in range(4)]
        ax.bar(x + (si - 0.5) * 0.35, h0_vals, width=0.35, color=colr, label=f"{sname} h0 rel err")
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_NAMES, rotation=15)
    ax.set_ylabel("Relative error")
    ax.set_title("nonuniform-bezier h0 relative error by phase")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    gt_n = [np.nanmean(fit_res["n_plan"][is_val & (stages == s)]) for s in range(4)]
    pr_n = [np.nanmean(nub_res["n_plan"][is_val & (stages == s)]) for s in range(4)]
    ax.bar(x - 0.18, gt_n, width=0.35, color="#7f7f7f", label="GT spline n_plan (val)")
    ax.bar(x + 0.18, pr_n, width=0.35, color="#d62728", label="Predicted n_plan (val)")
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_NAMES, rotation=15)
    ax.set_ylabel("Planned steps per call")
    ax.set_title("nonuniform-bezier planned horizon by phase (val)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Horizon growth and nonuniform-bezier timing by phase", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_horizon_and_timing.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=1900000)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--demos-file", type=Path, default=Path("data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5"))
    ap.add_argument("--source", type=Path, default=Path("data/robomimic/datasets/tool_hang/ph/low_dim_v15.hdf5"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/tool_hang/h59"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val_ids = [17, 87, 130, 153]
    train_ids = [i for i in range(200) if i not in val_ids][: args.n_train]
    demo_ids = val_ids + train_ids
    print(f"Selected demos: val={val_ids}, train={train_ids}", flush=True)

    phase_cache = args.out_dir / "demo_phases.npz"
    if phase_cache.exists():
        cached = np.load(phase_cache)
        if all(f"demo_{did}" in cached.files for did in demo_ids):
            print(f"Loaded cached demo phases from {phase_cache}", flush=True)
            stage_map = {did: cached[f"demo_{did}"] for did in demo_ids}
        else:
            stage_map = None
    else:
        stage_map = None
    if stage_map is None:
        print("Labeling demo phases in MuJoCo...", flush=True)
        stage_map = label_demo_phases(args.source, args.demos_file, demo_ids)
        np.savez_compressed(phase_cache, **{f"demo_{did}": arr for did, arr in stage_map.items()})

    demos_all = cl.load_demos(str(args.demos_file))
    obs_list, obs_win_list, true_list, stage_list, speed_lin_list, speed_ang_list, val_mask_list = [], [], [], [], [], [], []
    demo_row_slices = {}
    cursor = 0
    for did in demo_ids:
        d = demos_all[did]
        oi, ai = cl.chunk_index(len(d["obs"]))
        demo_row_slices[did] = slice(cursor, cursor + len(oi))
        cursor += len(oi)
        obs_list.append(d["obs"])
        obs_win_list.append(d["obs"][oi])
        true_list.append(d["actions"][ai[:, EXEC]])
        stage_list.append(stage_map[did])
        sl, sa = demo_speeds(d["actions"])
        speed_lin_list.append(sl)
        speed_ang_list.append(sa)
        val_mask_list.append(np.full(len(oi), did in val_ids, dtype=bool))

    ch_obs = np.concatenate(obs_win_list, axis=0)
    true_exec = np.concatenate(true_list, axis=0)
    stages = np.concatenate(stage_list, axis=0)
    lin_speed = np.concatenate(speed_lin_list, axis=0)
    ang_speed = np.concatenate(speed_ang_list, axis=0)
    is_val = np.concatenate(val_mask_list, axis=0)

    print(f"Total states: {len(stages)} (val={is_val.sum()}, train={(~is_val).sum()})", flush=True)
    for s in range(5):
        name = STAGE_NAMES[s] if s < 4 else "post-hang"
        print(f"  stage {s} ({name:14s}): val={(is_val & (stages == s)).sum():4d}, train={(~is_val & (stages == s)).sum():4d}", flush=True)

    results = {}
    print("Evaluating dp-t (DDIM-10)...", flush=True)
    results["dp-t"] = eval_chunk_model(Path("checkpoints/dp-t"), args.step, ch_obs, true_exec, args.draws, args.batch, is_ddpm=True, ddim_steps=10)
    print("Evaluating chunk-rfm (NFE 10)...", flush=True)
    results["chunk-rfm"] = eval_chunk_model(Path("checkpoints/chunk-rfm"), args.step, ch_obs, true_exec, args.draws, args.batch, is_ddpm=False, nfe=10)
    ub_ckpt = Path("checkpoints/uniform-bezier") / f"ema_{args.step:07d}.pkl"
    if ub_ckpt.exists():
        print("Evaluating uniform-bezier (NFE 10)...", flush=True)
        results["uniform-bezier"] = eval_uniform_model(Path("checkpoints/uniform-bezier"), args.step, ch_obs, true_exec, args.draws, args.batch, nfe=10)
    print("Evaluating nonuniform-bezier (NFE 10) + s_h010_c1.8 fit...", flush=True)
    nub_res, fit_res = eval_nonuniform_model(Path("checkpoints/nonuniform-bezier"), args.step, ch_obs, obs_list, demo_ids, demo_row_slices, true_exec, args.draws, args.batch, nfe=10)
    results["nonuniform-bezier"] = nub_res
    results["s_h010_c1.8 fit"] = fit_res

    summary = {"step": args.step, "draws": args.draws, "val_ids": val_ids, "train_ids": train_ids, "splits": {}}
    for split_name, smask in (("val", is_val), ("train", ~is_val)):
        summary["splits"][split_name] = {}
        print(f"\n=== {split_name.upper()} (executed horizon mean | step-1 mean) ===")
        for mname, res in results.items():
            summary["splits"][split_name][mname] = {}
            ep = state_exec_error(res, "pos")
            er = state_exec_error(res, "rot")
            eg = state_exec_error(res, "grip")
            p1, r1 = res["pos"][:, 0], res["rot"][:, 0]
            overall = smask & (stages < 4)
            print(f"\n  {mname}: overall pos={np.nanmean(ep[overall]):.2f}mm (s1={np.nanmean(p1[overall]):.2f}), rot={np.nanmean(er[overall]):.2f}deg (s1={np.nanmean(r1[overall]):.2f}), grip={np.nanmean(eg[overall]):.4f}")
            summary["splits"][split_name][mname]["overall"] = {
                "pos_mm": float(np.nanmean(ep[overall])),
                "pos_s1_mm": float(np.nanmean(p1[overall])),
                "rot_deg": float(np.nanmean(er[overall])),
                "rot_s1_deg": float(np.nanmean(r1[overall])),
                "grip_err": float(np.nanmean(eg[overall])),
            }
            for s, sname in enumerate(STAGE_NAMES):
                m = smask & (stages == s)
                entry = {
                    "n": int(np.isfinite(ep[m]).sum()),
                    "pos_mm": float(np.nanmean(ep[m])),
                    "pos_med_mm": float(np.nanmedian(ep[m])),
                    "pos_s1_mm": float(np.nanmean(p1[m])),
                    "rot_deg": float(np.nanmean(er[m])),
                    "rot_med_deg": float(np.nanmedian(er[m])),
                    "rot_s1_deg": float(np.nanmean(r1[m])),
                    "grip_err": float(np.nanmean(eg[m])),
                }
                if "spread_pos" in res:
                    entry["spread_pos_mm"] = float(np.nanmean(res["spread_pos"][m]))
                    entry["spread_rot_deg"] = float(np.nanmean(res["spread_rot"][m]))
                if "h0_rel_err" in res:
                    entry["h0_rel_err"] = float(np.nanmean(res["h0_rel_err"][m]))
                    entry["tau_mae_s"] = float(np.nanmean(res["tau_mae_s"][m]))
                    entry["n_plan"] = float(np.nanmean(res["n_plan"][m]))
                summary["splits"][split_name][mname][sname] = entry
                extra = f" | spread={entry['spread_pos_mm']:.1f}mm/{entry['spread_rot_deg']:.2f}deg" if "spread_pos_mm" in entry else ""
                extra += f" | h0_err={entry['h0_rel_err']:.3f} n_plan={entry['n_plan']:.1f}" if "h0_rel_err" in entry else ""
                print(f"    {sname:15s}: pos={entry['pos_mm']:5.2f}mm (med {entry['pos_med_mm']:4.2f}, s1 {entry['pos_s1_mm']:4.2f}) | rot={entry['rot_deg']:4.2f}deg (med {entry['rot_med_deg']:4.2f}, s1 {entry['rot_s1_deg']:4.2f}) | grip={entry['grip_err']:.4f}{extra}")

    (args.out_dir / "phase_sample_error.json").write_text(json.dumps(summary, indent=2))
    make_plots(results, stages, is_val, lin_speed, args.out_dir)
    print(f"\nSaved summary and plots to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
