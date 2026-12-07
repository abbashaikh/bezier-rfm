"""H52: train the uniform 0.15 s Bézier RFM-T (9 control tokens) on Tool Hang with DP-T settings
(docs/tool_hang/uniform_bezier_rfm_plan.md, docs/tool_hang/uniform_bezier_rfm_impl.md §2.5).

Run from the repo root:
    uv run python scripts/train_uniform_bezier.py --run checkpoints/h52                  # full run (config budget)
    uv run python scripts/train_uniform_bezier.py --run checkpoints/h52 --resume         # continue after a stop
    uv run python scripts/train_uniform_bezier.py --run checkpoints/h52_smoke --steps 4000 --n-evals 2 --block-steps 1000 --wandb disabled
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import os
import pickle
import secrets
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import uniform_bezier_loader as ub
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.flow_matching import chunk
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import decay_mask, make_block, save_checkpoint

# Rotation angle bins of the per-token rotation MSE: [0, pi/2), [pi/2, 3pi/4), [3pi/4, pi].
ANGLE_BINS = (("0_90", 0.0, np.pi / 2), ("90_135", np.pi / 2, 3 * np.pi / 4), ("135_180", 3 * np.pi / 4, 4.0))


class Probe:
    """Fixed chunks, flow times and prior draws for the offline loss of one chunk set."""

    def __init__(self, idx, n, seed, t_p):
        """Draw the fixed probe of a set.

        Args:
            idx (np.ndarray): Chunk indices of the set.
            n (int): Number of draws.
            seed (int): Seed of the fixed choice.
            t_p (int): Tokens per chunk.
        """
        rng = np.random.default_rng(seed)
        self.rows = jnp.asarray(rng.choice(idx, n))
        # Stratified flow times: every tenth of [0, 1] gets n / 10 draws.
        self.t = jnp.asarray((np.arange(n) % 10 + rng.random(n)) / 10, jnp.float32)
        self.x0 = chunk.sample_prior(jax.random.PRNGKey(seed + 100), n, t_p)


@jax.jit
def _probe_se(model, x0, x1, t, obs):
    xt, u = chunk.geodesic(x0, x1, t)
    return (model(chunk.encode(xt), obs, t) - u) ** 2, jnp.linalg.norm(u[..., 3:6], axis=-1)


def offline_loss(model, data, probe):
    """Compute the term MSEs and the rotation MSE per angle bin on a probe.

    Args:
        model (nnx.Module): EMA model in eval mode.
        data (tuple): Device targets (chunk.ChunkState) and observations (N, 2, 53) of all chunks.
        probe (Probe): Fixed chunks, flow times and prior draws.

    Returns:
        dict: Scalar losses.
    """
    x1, obs = data
    se, theta = (np.asarray(a) for a in _probe_se(model, probe.x0, wl.take(x1, probe.rows), probe.t, obs[probe.rows]))
    out = {"loss/pos": float(se[..., :3].mean()), "loss/rot": float(se[..., 3:6].mean()),
           "loss/grip": float(se[..., 6].mean()), "loss/total": float(se.mean())}
    rot = se[..., 3:6].mean(-1)
    for name, lo, hi in ANGLE_BINS:
        m = (theta >= lo) & (theta < hi)
        out[f"rot_bin/{name}"] = float(rot[m].mean())
    return out


def save_resume(path, carry, block):
    """Write the full training state for resume, atomically.

    Args:
        path (Path): Output file.
        carry (tuple): Training carry (state, ema, step).
        block (int): Number of finished blocks.
    """
    leaves = [np.asarray(jax.random.key_data(a)) if jnp.issubdtype(a.dtype, jax.dtypes.prng_key) else np.asarray(a)
              for a in jax.tree.leaves(carry)]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"block": block, "leaves": leaves}, f)
    os.replace(tmp, path)


def load_resume(path, carry):
    """Read a resume file into the structure of a fresh carry.

    Args:
        path (Path): Resume file from save_resume.
        carry (tuple): Fresh carry with the same structure.

    Returns:
        tuple: Restored carry on the device and the number of finished blocks.
    """
    with open(path, "rb") as f:
        d = pickle.load(f)
    ref, treedef = jax.tree.flatten(carry)
    leaves = [jax.random.wrap_key_data(v, impl=jax.random.key_impl(r)) if jnp.issubdtype(r.dtype, jax.dtypes.prng_key)
              else jnp.asarray(v) for v, r in zip(d["leaves"], ref)]
    return jax.tree.unflatten(treedef, leaves), d["block"]


def init_wandb(cfg, run_dir, mode):
    """Start or resume the W&B run of this training run.

    Args:
        cfg (dict): Run config with wandb_id and wandb_project.
        run_dir (Path): Run directory.
        mode (str): online, offline or disabled.

    Returns:
        wandb.Run: The run, or None when disabled.
    """
    if mode == "disabled":
        return None
    import wandb

    # Shared mode lets the evaluator write to the same run at the same time.
    settings = wandb.Settings(mode="shared", x_primary=True, x_label="train") if mode == "online" else \
        wandb.Settings(mode=mode)
    run = wandb.init(project=cfg["wandb_project"], name=run_dir.name, id=cfg["wandb_id"], resume="allow", config=cfg,
                     dir=str(run_dir), settings=settings)
    run.define_metric("trainer/step")
    for prefix in ("train/*", "val/*", "trainset/*"):
        run.define_metric(prefix, step_metric="trainer/step")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_uniform_bezier.json")
    ap.add_argument("--run", required=True, help="run directory, e.g. checkpoints/h52")
    ap.add_argument("--steps", type=int, help="gradient steps (overrides the config)")
    ap.add_argument("--n-evals", type=int, help="evaluation points (overrides the config)")
    ap.add_argument("--block-steps", type=int, help="steps per jitted block (overrides the config)")
    ap.add_argument("--fits-dir", help="grid fit directory (overrides the config)")
    ap.add_argument("--demos", type=int, nargs="*", help="demo subset (overrides the config; local smoke tests only)")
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
        for k in ("steps", "n_evals", "block_steps", "fits_dir", "demos"):
            if getattr(args, k) is not None:
                cfg[k] = getattr(args, k)
    n_blocks = cfg["steps"] // cfg["block_steps"]
    blocks_per_eval = n_blocks // cfg["n_evals"]
    if n_blocks * cfg["block_steps"] != cfg["steps"] or blocks_per_eval * cfg["n_evals"] != n_blocks:
        raise SystemExit("steps must be a multiple of n_evals * block_steps")

    # ---- data, split, scales (DP: scales from all demos)
    with h5py.File(cfg["data"], "r") as f:
        n_demos = len(f["data"])
    demo_ids = cfg.get("demos") or list(range(n_demos))
    obs = ub.load_obs(cfg["data"], demo_ids)
    w = ub.make_windows(obs, ub.load_fits(Path(cfg["fits_dir"]), demo_ids), demo_ids)
    val = wl.val_demos(n_demos, cfg["val_ratio"], cfg["split_seed"])
    if args.resume:
        stats, saved_val = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
        if not np.array_equal(saved_val, val):
            raise SystemExit("the validation demos differ from stats.json")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        wl.save_stats(run_dir / "stats.json", ub.fit_stats(obs, w), val)
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    ch = ub.normalize(w, stats)
    is_val = np.isin(ch["demo"], val)
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    data = jax.device_put((chunk.ChunkState(ch["pos"], ch["rot"], ch["grip"]), ch["obs"]))
    # A demo subset without validation demos (local smoke test) has no val probe.
    probes = {name: Probe(idx, cfg["probe_draws"], seed, cfg["t_p"])
              for name, idx, seed in (("val", va_idx, 1), ("trainset", tr_idx, 2)) if len(idx)}
    if not args.resume:
        cfg.update({"val_demos": val.tolist(), "n_train_chunks": len(tr_idx), "n_val_chunks": len(va_idx),
                    "wandb_id": secrets.token_hex(4)})
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"validation demos {val.tolist()}; {len(tr_idx)} training and {len(va_idx)} validation chunks", flush=True)

    # ---- model, optimizer, loss
    model = ChunkTransformer(nnx.Rngs(params=cfg["seed"], dropout=cfg["seed"] + 1), t_p=cfg["t_p"], dropout=cfg["dropout"])
    ema_model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), t_p=cfg["t_p"], dropout=cfg["dropout"])
    ema_model.eval()
    tr_dev = jnp.asarray(tr_idx)
    x1_all, obs_all = data

    def loss_fn(m, key):
        ki, k0, kt = jax.random.split(key, 3)
        # Batch indices are drawn inside the scan from the training chunks on the device.
        idx = tr_dev[jax.random.randint(ki, (cfg["batch"],), 0, tr_dev.shape[0])]
        x0 = chunk.sample_prior(k0, cfg["batch"], cfg["t_p"])
        terms, theta = chunk.loss(m, x0, wl.take(x1_all, idx), jax.random.uniform(kt, (cfg["batch"],)), obs_all[idx])
        terms = terms.mean(0)
        aux = jnp.concatenate([terms, jnp.stack([theta.max(), jnp.mean(theta > np.pi - 1e-2)])])
        return terms @ chunk.WEIGHTS, aux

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
               **{f"train/{n}": float(a) for n, a in zip(chunk.TERMS, aux[:, :3].mean(0))},
               "train/max_theta": float(aux[:, 3].max()), "train/frac_near_pi": float(aux[:, 4].mean()),
               "train/step_time_ms": 1e3 * dt / cfg["block_steps"],
               "train/peak_mem_gb": mem.get("peak_bytes_in_use", 0) / 1e9}
        line = (f"block {b} step {step} loss {rec['train/loss']:.4f} "
                + " ".join(f"{n} {rec['train/' + n]:.4f}" for n in chunk.TERMS)
                + f" max_theta {rec['train/max_theta']:.5f} near_pi {rec['train/frac_near_pi']:.4f}"
                + f" lr {rec['train/lr']:.2e} {rec['train/step_time_ms']:.1f} ms/step peak {rec['train/peak_mem_gb']:.2f} GB")
        if (b + 1) % blocks_per_eval == 0:
            ema = carry[1]
            nnx.update(ema_model, ema)
            t0 = time.time()
            for name, probe in probes.items():
                rec.update({f"{name}/{k}": v for k, v in offline_loss(ema_model, data, probe).items()})
            save_checkpoint(run_dir, jax.device_get(ema), name=f"ema_{step:07d}.pkl")
            save_resume(run_dir / "resume.pkl", carry, b + 1)
            line += "".join(f" | {name} loss {rec[f'{name}/loss/total']:.4f} rot bins "
                            + " ".join(f"{rec[f'{name}/rot_bin/{n}']:.4f}" for n, _, _ in ANGLE_BINS) for name in probes)
            line += f" | eval {time.time() - t0:.0f}s"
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
