"""H60: Decouple nonuniform-bezier decode-time tau error from learned (pos, rot, grip) control-point error.

Compares four combinations on locally available fit demos (val: demo_17; train: demo_0, demo_1) alongside uniform-bezier:
  A: GT pose + GT tau (spline fit floor)
  B: GT pose + Pred tau (pure decode-time timing error)
  C: Pred pose + GT tau (pure learned control-point error)
  D: Pred pose + Pred tau (full nonuniform-bezier policy)

Run from the repo root:
    uv run python scripts/decouple_nub_timing.py
"""

import argparse
import json
import sys
from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_sample_error import (
    HORIZON,
    STAGE_NAMES,
    decode_nub_batch,
    draw_spread,
    eval_uniform_model,
    masked_mean,
)
from sample_error import EXEC, errors

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params


def summarize_combo(pred, valid, true_rep, draws):
    """Aggregate per-step errors, executed-horizon errors, and multi-draw spread for one combination.

    Args:
        pred (np.ndarray): Predicted actions, shape (N * draws, 8, 7).
        valid (np.ndarray): Valid step mask, shape (N * draws, 8).
        true_rep (np.ndarray): Ground-truth actions repeated per draw, shape (N * draws, 8, 7).
        draws (int): Number of draws per state.

    Returns:
        dict: Per-state errors (pos, rot, grip) (N, 8), valid (N, 8), exec errors (N,), and spreads (N,).
    """
    n = len(pred) // draws
    pos, rot, grip = errors(pred, true_rep)
    pos_d = pos.reshape(n, draws, HORIZON)
    rot_d = rot.reshape(n, draws, HORIZON)
    grip_d = grip.reshape(n, draws, HORIZON)
    val_d = valid.reshape(n, draws, HORIZON)
    cnt = np.maximum(val_d.sum(axis=1), 1)
    sp, sr, sg = draw_spread(pred, valid, draws)
    return {
        "pos": (pos_d * val_d).sum(axis=1) / cnt,
        "rot": (rot_d * val_d).sum(axis=1) / cnt,
        "grip": (grip_d * val_d).sum(axis=1) / cnt,
        "valid": val_d.any(axis=1),
        "exec_pos": masked_mean(pos, valid).reshape(n, draws).mean(axis=1),
        "exec_rot": masked_mean(rot, valid).reshape(n, draws).mean(axis=1),
        "exec_grip": masked_mean(grip, valid).reshape(n, draws).mean(axis=1),
        "spread_pos": sp,
        "spread_rot": sr,
        "spread_grip": sg,
    }


def make_plot(combos, stages, is_val, out_path):
    """Plot the 2x2 timing decoupling results (phase bars and assemble-frame horizon curves).

    Args:
        combos (dict): Map from label to summary dict.
        stages (np.ndarray): Tool Hang stage per state, shape (N,).
        is_val (np.ndarray): Validation split mask, shape (N,).
        out_path (Path): Output PNG path.
    """
    order = ["A: GT pose + GT tau", "B: GT pose + Pred tau", "C: Pred pose + GT tau", "D: Pred pose + Pred tau", "uniform-bezier"]
    colors = {
        "A: GT pose + GT tau": "#7f7f7f",
        "B: GT pose + Pred tau": "#9467bd",
        "C: Pred pose + GT tau": "#ff7f0e",
        "D: Pred pose + Pred tau": "#d62728",
        "uniform-bezier": "#2ca02c",
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    x = np.arange(len(STAGE_NAMES))
    w = 0.8 / len(order)

    # Row 0: Val (demo_17) phase errors (pos, rot) and draw spread (rot).
    for col, (key, ylabel) in enumerate((("exec_pos", "Val pos error (mm)"), ("exec_rot", "Val rot error (deg)"), ("spread_rot", "Val rot draw spread (deg)"))):
        ax = axes[0, col]
        for mi, name in enumerate(order):
            vals = combos[name][key]
            means = [vals[is_val & (stages == s)].mean() for s in range(4)]
            ax.bar(x + (mi - 0.5 * (len(order) - 1)) * w, means, width=w, color=colors[name], alpha=0.88, label=name if col == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(STAGE_NAMES, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Val (demo_17) — {ylabel}")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=8)

    # Row 1: Horizon step curves (1..8) on Val assemble frame (pos, rot) + Train (demo_0, demo_1) assemble frame bars.
    steps = np.arange(1, HORIZON + 1)
    for col, (mkey, ylabel) in enumerate((("pos", "Val assemble pos (mm)"), ("rot", "Val assemble rot (deg)"))):
        ax = axes[1, col]
        m = is_val & (stages == 1)
        for name in order:
            vals = combos[name][mkey][m]
            vm = combos[name]["valid"][m]
            curve = [(vals[vm[:, k], k].mean() if vm[:, k].any() else np.nan) for k in range(HORIZON)]
            ax.plot(steps, curve, marker="o", color=colors[name], label=name)
        ax.set_xlabel("Future step k (20 Hz)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} over horizon")
        ax.grid(alpha=0.3)
    axes[1, 0].legend(frameon=False, fontsize=8)

    # Bottom-right: Train (demo_0, demo_1) phase position error.
    ax = axes[1, 2]
    for mi, name in enumerate(order):
        vals = combos[name]["exec_pos"]
        means = [vals[(~is_val) & (stages == s)].mean() for s in range(4)]
        ax.bar(x + (mi - 0.5 * (len(order) - 1)) * w, means, width=w, color=colors[name], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_NAMES, rotation=15)
    ax.set_ylabel("Train pos error (mm)")
    ax.set_title("Train (demo_0, demo_1) — pos error (mm)")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("H60: Decoupling decode-time tau error from learned control-point error (step 1.9M, 4 draws)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=1900000)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--demos-file", type=Path, default=Path("data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5"))
    ap.add_argument("--phase-cache", type=Path, default=Path("docs/tool_hang/h59/demo_phases.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/tool_hang/h60"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val_ids = [17]
    train_ids = [0, 1]
    demo_ids = val_ids + train_ids
    cached = np.load(args.phase_cache)
    demos_all = cl.load_demos(str(args.demos_file))

    obs_list, obs_win_list, true_list, stage_list, val_mask_list = [], [], [], [], []
    for did in demo_ids:
        d = demos_all[did]
        oi, ai = cl.chunk_index(len(d["obs"]))
        obs_list.append(d["obs"])
        obs_win_list.append(d["obs"][oi])
        true_list.append(d["actions"][ai[:, EXEC]])
        stage_list.append(cached[f"demo_{did}"])
        val_mask_list.append(np.full(len(oi), did in val_ids, dtype=bool))

    ch_obs = np.concatenate(obs_win_list, axis=0)
    true_exec = np.concatenate(true_list, axis=0)
    stages = np.concatenate(stage_list, axis=0)
    is_val = np.concatenate(val_mask_list, axis=0)
    n = len(stages)

    # Load nonuniform-bezier model, stats, and GT spline windows.
    run_dir = Path("checkpoints/nonuniform-bezier")
    cfg = json.loads((run_dir / "config.json").read_text())
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=nub.NonUniformStats)
    fits = nb.load_fits(Path(cfg["fits_dir"]), demo_ids)
    w_raw = nb.make_windows(obs_list, fits, demo_ids)
    w_norm = nb.normalize(w_raw, stats)

    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_in=11, tok_out=8, t_p=cfg["t_p"], dropout=cfg["dropout"])
    load_params(model, run_dir / f"ema_{args.step:07d}.pkl")
    model.eval()
    run_fn = jax.jit(lambda m, o, k: nub.sample(m, nub.sample_prior(k, o.shape[0]), o, 10))

    obs_rep = np.repeat(w_norm["obs"], args.draws, axis=0)
    key = jax.random.PRNGKey(0)
    p_pos, p_rot, p_grip, p_tau = [], [], [], []
    for b in range(0, len(obs_rep), args.batch):
        key, sub = jax.random.split(key)
        x = jax.device_get(run_fn(model, obs_rep[b : b + args.batch], sub))
        p_pos.append(np.asarray(x.pos))
        p_rot.append(np.asarray(x.rot))
        p_grip.append(np.asarray(x.grip))
        p_tau.append(nb.unnormalize_tau(x.tau, stats))
    pred_pos = np.concatenate(p_pos, axis=0)
    pred_rot = np.concatenate(p_rot, axis=0)
    pred_grip = np.concatenate(p_grip, axis=0)
    pred_tau = np.concatenate(p_tau, axis=0)

    gt_pos = np.repeat(w_norm["pos"], args.draws, axis=0)
    gt_rot = np.repeat(w_norm["rot"], args.draws, axis=0)
    gt_grip = np.repeat(w_norm["grip"], args.draws, axis=0)
    gt_tau = np.repeat(w_raw["tau"], args.draws, axis=0)
    true_rep = np.repeat(true_exec, args.draws, axis=0)

    combos = {}
    for label, (po, ro, gr, ta) in (
        ("A: GT pose + GT tau", (gt_pos, gt_rot, gt_grip, gt_tau)),
        ("B: GT pose + Pred tau", (gt_pos, gt_rot, gt_grip, pred_tau)),
        ("C: Pred pose + GT tau", (pred_pos, pred_rot, pred_grip, gt_tau)),
        ("D: Pred pose + Pred tau", (pred_pos, pred_rot, pred_grip, pred_tau)),
    ):
        act, val, _, _ = decode_nub_batch(po, ro, gr, ta, stats)
        combos[label] = summarize_combo(act, val, true_rep, args.draws)

    ub_res = eval_uniform_model(Path("checkpoints/uniform-bezier"), args.step, ch_obs, true_exec, args.draws, args.batch, nfe=10)
    ub_res["exec_pos"] = ub_res["pos"].mean(axis=1)
    ub_res["exec_rot"] = ub_res["rot"].mean(axis=1)
    ub_res["exec_grip"] = ub_res["grip"].mean(axis=1)
    combos["uniform-bezier"] = ub_res

    summary = {}
    for split_name, smask in (("val_demo17", is_val), ("train_demo0_1", ~is_val)):
        summary[split_name] = {}
        print(f"\n=== {split_name} (n={smask.sum()}) ===")
        for label, res in combos.items():
            ov = smask & (stages < 4)
            af = smask & (stages == 1)
            s8_af_m = af & res["valid"][:, 7]
            entry = {
                "overall_pos_mm": float(res["exec_pos"][ov].mean()),
                "overall_rot_deg": float(res["exec_rot"][ov].mean()),
                "overall_grip": float(res["exec_grip"][ov].mean()),
                "assemble_pos_mm": float(res["exec_pos"][af].mean()),
                "assemble_rot_deg": float(res["exec_rot"][af].mean()),
                "assemble_s1_pos_mm": float(res["pos"][af, 0].mean()),
                "assemble_s1_rot_deg": float(res["rot"][af, 0].mean()),
                "assemble_s8_pos_mm": float(res["pos"][s8_af_m, 7].mean()) if s8_af_m.any() else float("nan"),
                "assemble_s8_rot_deg": float(res["rot"][s8_af_m, 7].mean()) if s8_af_m.any() else float("nan"),
                "assemble_spread_pos_mm": float(res["spread_pos"][af].mean()),
                "assemble_spread_rot_deg": float(res["spread_rot"][af].mean()),
            }
            summary[split_name][label] = entry
            print(
                f"  {label:24s} | overall {entry['overall_pos_mm']:5.2f}mm / {entry['overall_rot_deg']:4.2f}deg | "
                f"assemble {entry['assemble_pos_mm']:5.2f}mm / {entry['assemble_rot_deg']:4.2f}deg "
                f"(s1 {entry['assemble_s1_pos_mm']:4.2f}/{entry['assemble_s1_rot_deg']:4.2f}, "
                f"s8 {entry['assemble_s8_pos_mm']:5.2f}/{entry['assemble_s8_rot_deg']:4.2f}) | "
                f"spread {entry['assemble_spread_pos_mm']:4.2f}mm / {entry['assemble_spread_rot_deg']:4.2f}deg"
            )

    (args.out_dir / "decouple_timing.json").write_text(json.dumps(summary, indent=2))
    make_plot(combos, stages, is_val, args.out_dir / "fig_decouple_timing.png")
    print(f"\nSaved results to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
