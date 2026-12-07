"""H51: train the Euclidean DDPM DP-T on Tool Hang chunks with DP-T settings (docs/tool_hang/ddpm_implementation_plan.md §5).

Run from the repo root:
    uv run python scripts/train_ddpm.py --run checkpoints/h51                      # full run (config budget)
    uv run python scripts/train_ddpm.py --run checkpoints/h51 --resume             # continue after a stop
    uv run python scripts/train_ddpm.py --run checkpoints/h51_smoke --steps 4000 --n-evals 2 --wandb disabled
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import secrets
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.diffusion import ddpm
from bezier_rfm.flow_matching.chunk import ChunkStats
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import decay_mask, make_block, save_checkpoint
from train import init_wandb, load_resume, save_resume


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_ddpm.json")
    ap.add_argument("--run", required=True, help="run directory, e.g. checkpoints/h51")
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
    val = wl.val_demos(len(demos), cfg["val_ratio"], cfg["split_seed"])
    if args.resume:
        stats, saved_val = wl.load_stats(run_dir / "stats.json", cls=ChunkStats)
        if not np.array_equal(saved_val, val):
            raise SystemExit("the validation demos differ from stats.json")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        wl.save_stats(run_dir / "stats.json", cl.fit_stats(demos), val)
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=ChunkStats)
    ch = cl.make_chunks(demos, stats)
    is_val = np.isin(ch["demo"], val)
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    # The 10-D targets [pos, rot6d, grip] are built once and kept on the device.
    data = jax.device_put((ddpm.encode(jnp.asarray(ch["pos"]), jnp.asarray(ch["rot"]), jnp.asarray(ch["grip"])),
                           ch["obs"]))
    sched = ddpm.make_schedule(cfg["num_train_timesteps"])
    n_k = cfg["num_train_timesteps"]
    probes = {"val": Probe(va_idx, cfg["probe_draws"], 1, n_k), "trainset": Probe(tr_idx, cfg["probe_draws"], 2, n_k)}
    if not args.resume:
        cfg.update({"val_demos": val.tolist(), "n_train_chunks": len(tr_idx), "n_val_chunks": len(va_idx),
                    "wandb_id": secrets.token_hex(4)})
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"validation demos {val.tolist()}; {len(tr_idx)} training and {len(va_idx)} validation chunks", flush=True)

    # ---- model, optimizer, loss
    new_model = lambda seed: ChunkTransformer(nnx.Rngs(params=seed, dropout=seed + 1), tok_out=10,
                                              dropout=cfg["dropout"], time_emb="dp")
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
