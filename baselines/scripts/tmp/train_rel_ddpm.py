"""Train the relative-pose Euclidean DDPM DP-T (chunk tokens relative to the latest achieved grip-site pose along table
axes) on Tool Hang chunks with DP-T settings (docs/tool_hang/tmp/relative_baselines_plan.md §2A).

Run from the repo root:
    uv run python baselines/scripts/tmp/train_rel_ddpm.py --run checkpoints/dp-t_rel                  # full run (config budget)
    uv run python baselines/scripts/tmp/train_rel_ddpm.py --run checkpoints/dp-t_rel --resume         # continue after a stop
    uv run python baselines/scripts/tmp/train_rel_ddpm.py --run checkpoints/dp-t_rel_smoke --steps 2000 --n-evals 2 --block-steps 1000 --wandb disabled
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rel_common as rc
from baselines.common import demos as cl
from bezier_rfm.datasets.split import load_stats, save_stats, val_demos
from baselines.dp_t import ddpm
from baselines.dp_t.time_emb import DPChunkTransformer
from bezier_rfm.training import decay_mask, init_wandb, load_resume, make_block, save_checkpoint, save_resume


class Probe:
    """Fixed chunks, diffusion steps and noise draws for the offline loss of one chunk set."""

    def __init__(self, idx, n, seed, n_k):
        """Draw the fixed probe of a set.

        Args:
            idx (np.ndarray): Chunk indices of the set.
            n (int): Number of draws.
            seed (int): Seed of the fixed choice.
            n_k (int): Number of diffusion steps.
        """
        rng = np.random.default_rng(seed)
        self.rows = jnp.asarray(rng.choice(idx, n))
        # Stratified steps: every k gets n / n_k draws.
        self.k = jnp.asarray(np.arange(n) % n_k, jnp.int32)
        self.eps = jax.random.normal(jax.random.PRNGKey(seed + 100), (n, ddpm.T_P, 10))


def offline_loss(model, sched, data, probe):
    """Compute the term MSEs of the EMA model on a probe.

    Args:
        model (nnx.Module): EMA model in eval mode.
        sched (ddpm.Schedule): Schedule.
        data (tuple): Device chunks (N, T_P, 10) and observations (N, 2, 53).
        probe (Probe): Fixed chunks, steps and noise draws.

    Returns:
        dict: Scalar losses.
    """
    x0, obs = data
    terms = np.asarray(_probe_terms(model, sched, x0[probe.rows], probe.eps, probe.k, obs[probe.rows])).mean(0)
    return {**{f"loss/{n}": float(v) for n, v in zip(ddpm.TERMS, terms)}, "loss/total": float(terms @ ddpm.WEIGHTS)}


@jax.jit
def _probe_terms(model, sched, x0, eps, k, obs):
    return ddpm.loss(model, sched, x0, eps, k, obs)


def check_targets(demos, w, x0, stats, tol=1e-6):
    """Check that all targets lie in [-1, 1] and that they map back to the demo actions in the world frame.

    Args:
        demos (list): Demo dicts from cl.load_demos.
        w (dict): Relative chunks from rc.load_rel_chunks.
        x0 (np.ndarray): Targets, shape (N, T_P, 10).
        stats (rc.RelDPStats): Scales.
        tol (float): Tolerance in m, rad and normalized units.
    """
    a = rc.chunk_actions_world(demos)
    pos, rot, grip = rc.decode_rel_dp(x0, stats)
    pos, rot = rc.to_world_poses(pos, rot, w["ref_pos"], w["ref_rot"])
    e_pos = np.abs(pos - a[..., :3]).max()
    e_rot = (Rotation.from_matrix(rot.reshape(-1, 3, 3)).inv() * Rotation.from_rotvec(a[..., 3:6].reshape(-1, 3))).magnitude().max()
    e_grip = np.abs(grip - a[..., 6]).max()
    # The last term allows float32 rounding of the stats at the range ends.
    inside = np.mean(np.abs(x0[..., :9]) <= 1.0 + tol)
    ok = inside == 1.0 and max(e_pos, e_rot, e_grip) < tol
    print(f"{'PASS' if ok else 'FAIL'} targets: {100 * inside:.4f}% of pos/rot6d in [-1, 1] (max |x| "
          f"{np.abs(x0[..., :9]).max():.6f}), grip range [{x0[..., 9].min():.3f}, {x0[..., 9].max():.3f}]; world round "
          f"trip pos {e_pos:.2e} m rot {e_rot:.2e} rad grip {e_grip:.2e}", flush=True)
    if not ok:
        raise SystemExit("target check failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_ddpm_rel.json")
    ap.add_argument("--run", required=True, help="run directory, e.g. checkpoints/dp-t_rel")
    ap.add_argument("--steps", type=int, help="gradient steps (overrides the config)")
    ap.add_argument("--n-evals", type=int, help="evaluation points (overrides the config)")
    ap.add_argument("--block-steps", type=int, help="steps per jitted block (overrides the config)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/resume.pkl with the saved config")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    args = ap.parse_args()
    run_dir = Path(args.run)

    # ---- config: the saved one on resume, else the file plus flags
    if args.resume:
        cfg = json.loads((run_dir / "config.json").read_text())
    else:
        if (run_dir / "resume.pkl").exists():
            raise SystemExit(f"{run_dir} has a resume file; pass --resume or choose a new --run")
        cfg = json.loads(Path(args.config).read_text())
        for k in ("steps", "n_evals", "block_steps"):
            if getattr(args, k) is not None:
                cfg[k] = getattr(args, k)
    n_blocks = cfg["steps"] // cfg["block_steps"]
    blocks_per_eval = n_blocks // cfg["n_evals"]
    if n_blocks * cfg["block_steps"] != cfg["steps"] or blocks_per_eval * cfg["n_evals"] != n_blocks:
        raise SystemExit("steps must be a multiple of n_evals * block_steps")

    # ---- data, split, scales (DP: scales from all demos)
    demos = cl.load_demos(cfg["data"])
    val = val_demos(len(demos), cfg["val_ratio"], cfg["split_seed"])
    w = rc.load_rel_chunks(demos)
    if args.resume:
        stats, saved_val = load_stats(run_dir / "stats.json", cls=rc.RelDPStats)
        if not np.array_equal(saved_val, val):
            raise SystemExit("the validation demos differ from stats.json")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_stats(run_dir / "stats.json", rc.fit_rel_dp_stats([d["obs"] for d in demos], w), val)
        stats, _ = load_stats(run_dir / "stats.json", cls=rc.RelDPStats)
    print(f"pos_max_abs {np.round(1e3 * np.asarray(stats.pos_max_abs), 1).tolist()} mm; rot6d min "
          f"{np.round(np.asarray(stats.rot6d_min), 3).tolist()} max {np.round(np.asarray(stats.rot6d_max), 3).tolist()}", flush=True)
    # The 10-D targets [pos, rot6d, grip] are built once and kept on the device.
    x0_np, obs_np = rc.normalize_rel_dp(w, stats)
    check_targets(demos, w, x0_np, stats)
    is_val = np.isin(w["demo"], val)
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    data = jax.device_put((x0_np, obs_np))
    del w
    sched = ddpm.make_schedule(cfg["num_train_timesteps"])
    n_k = cfg["num_train_timesteps"]
    probes = {"val": Probe(va_idx, cfg["probe_draws"], 1, n_k), "trainset": Probe(tr_idx, cfg["probe_draws"], 2, n_k)}
    if not args.resume:
        cfg.update({"val_demos": val.tolist(), "n_train_chunks": len(tr_idx), "n_val_chunks": len(va_idx),
                    "wandb_id": secrets.token_hex(4)})
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"validation demos {val.tolist()}; {len(tr_idx)} training and {len(va_idx)} validation chunks", flush=True)

    # ---- model, optimizer, loss
    new_model = lambda seed: DPChunkTransformer(nnx.Rngs(params=seed, dropout=seed + 1), tok_out=10,
                                                dropout=cfg["dropout"])
    model, ema_model = new_model(cfg["seed"]), new_model(0)
    ema_model.eval()
    tr_dev = jnp.asarray(tr_idx)
    x0_all, obs_all = data

    def loss_fn(m, key):
        ki, ke, kk = jax.random.split(key, 3)
        # Batch indices are drawn inside the scan from the training chunks on the device.
        idx = tr_dev[jax.random.randint(ki, (cfg["batch"],), 0, tr_dev.shape[0])]
        eps = jax.random.normal(ke, (cfg["batch"], ddpm.T_P, 10))
        k = jax.random.randint(kk, (cfg["batch"],), 0, n_k)
        terms = ddpm.loss(m, sched, x0_all[idx], eps, k, obs_all[idx]).mean(0)
        return terms @ ddpm.WEIGHTS, terms

    _, carry, run_block, schedule = make_block(
        model, loss_fn, cfg["steps"], cfg["lr"], cfg["warmup"], tuple(cfg["betas"]), cfg["weight_decay"],
        cfg["ema_power"], cfg["ema_max"], wd_mask=decay_mask)
    start = 0
    if args.resume:
        carry, start = load_resume(run_dir / "resume.pkl", carry)
        print(f"resumed after block {start} (step {start * cfg['block_steps']})", flush=True)
    wb = init_wandb(cfg, run_dir, args.wandb)
    key = jax.random.PRNGKey(cfg["seed"] + 2)
    log = open(run_dir / "train_log.txt", "a")
    t_last = time.time()

    for b in range(start, n_blocks):
        carry, (loss, aux) = run_block(carry, jax.random.split(jax.random.fold_in(key, b), cfg["block_steps"]))
        loss, aux = np.asarray(loss), np.asarray(aux)
        step = (b + 1) * cfg["block_steps"]
        if not np.isfinite(loss).all():
            # Fail fast: the last resume file is from the previous evaluation, before this block.
            raise SystemExit(f"non-finite loss in block {b} (steps {step - cfg['block_steps']}..{step})")
        dt = time.time() - t_last
        t_last = time.time()
        mem = jax.devices()[0].memory_stats() or {}
        rec = {"trainer/step": step, "train/loss": float(loss.mean()), "train/lr": float(schedule(step)),
               **{f"train/{n}": float(a) for n, a in zip(ddpm.TERMS, aux.mean(0))},
               "train/step_time_ms": 1e3 * dt / cfg["block_steps"],
               "train/peak_mem_gb": mem.get("peak_bytes_in_use", 0) / 1e9}
        line = (f"block {b} step {step} loss {rec['train/loss']:.4f} "
                + " ".join(f"{n} {rec['train/' + n]:.4f}" for n in ddpm.TERMS)
                + f" lr {rec['train/lr']:.2e} {rec['train/step_time_ms']:.1f} ms/step peak {rec['train/peak_mem_gb']:.2f} GB")
        if (b + 1) % blocks_per_eval == 0:
            ema = carry[1]
            nnx.update(ema_model, ema)
            t0 = time.time()
            for name, probe in probes.items():
                rec.update({f"{name}/{k}": v for k, v in offline_loss(ema_model, sched, data, probe).items()})
            save_checkpoint(run_dir, jax.device_get(ema), name=f"ema_{step:07d}.pkl")
            save_resume(run_dir / "resume.pkl", carry, b + 1)
            line += (f" | val loss {rec['val/loss/total']:.4f} trainset loss {rec['trainset/loss/total']:.4f}"
                     f" val " + " ".join(f"{n} {rec[f'val/loss/{n}']:.4f}" for n in ddpm.TERMS)
                     + f" | eval {time.time() - t0:.0f}s")
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            t_last = time.time()
        if wb is not None:
            wb.log(rec)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    log.close()
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
