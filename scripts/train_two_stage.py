"""Train one stage of the two-stage policy (plan.md 11): Stage 1 PoseRFM or Stage 2 TimingGripperNet, own optimizer each.

Run from the repo root:
    uv run python scripts/train_two_stage.py --stage pose --run checkpoints/h36_pose --steps 20000 --block-steps 500 --n-evals 20 --wandb disabled
    uv run python scripts/train_two_stage.py --stage timing --run checkpoints/h36_timing --steps 20000 --block-steps 500 --n-evals 20 --wandb disabled
    uv run python scripts/train_two_stage.py --stage pose --run checkpoints/h36_pose --resume   # continue after a stop
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import secrets
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.models.two_stage import PoseRFM, TimingGripperNet
from bezier_rfm.training import decay_mask, make_block, save_checkpoint
from train import load_resume, save_resume

N_BIN = 10


class Probe:
    """Fixed windows, flow times and prior key for the offline metrics of one window set."""

    def __init__(self, idx, n, seed):
        """Draw the fixed windows of a set.

        Args:
            idx (np.ndarray): Window indices of the set.
            n (int): Number of draws (with replacement).
            seed (int): Seed of the fixed choice.
        """
        rng = np.random.default_rng(seed)
        self.rows = jnp.asarray(rng.choice(idx, n))
        # Stratified flow times, so every bin gets n / N_BIN draws.
        self.t = jnp.asarray((np.arange(n) % N_BIN + rng.random(n)) / N_BIN, jnp.float32)
        self.key = jax.random.PRNGKey(100)


@jax.jit
def _pose_terms(model, x1, cond, t, key, stats):
    x0 = ts.sample_prior(key, cond.q0_pos, cond.q0_rot, stats)
    return ts.loss1(model, x0, x1, t, cond, stats)


@jax.jit
def _timing_metrics(model, x1, cond, target, stats):
    terms = ts.loss2(model, x1, cond, target, stats)
    h, g = ts.predict_timing(model, x1, cond, stats)
    rel = jnp.abs(h / jnp.exp(target.log_h) - 1.0)
    acc = jnp.mean((g > 0) == (target.grip > 0.5), -1)
    return terms, rel, acc


def offline_metrics(stage, model, data, stats, probe):
    """Compute the offline metrics of the EMA model on a probe.

    Args:
        stage (str): "pose" or "timing".
        model (nnx.Module): EMA model in eval mode.
        data (tuple): Device poses (ts.PoseState), timing (ts.Timing) and conditioning (ts.Cond) of all windows.
        stats (ts.Stats): Scales.
        probe (Probe): Fixed windows and flow times.

    Returns:
        dict: Scalar metrics.
    """
    x1, tg, cond = wl.take(data, probe.rows)
    if stage == "pose":
        terms = np.asarray(_pose_terms(model, x1, cond, probe.t, probe.key, stats))
        bins = np.minimum((np.asarray(probe.t) * N_BIN).astype(int), N_BIN - 1)
        out = {f"loss/{n}": float(terms[:, j].mean()) for j, n in enumerate(ts.TERMS1)}
        out["loss/total"] = float(terms.sum(1).mean())
        for b in range(N_BIN):
            out[f"loss_bin{b}/total"] = float(terms[bins == b].sum(1).mean())
        return out
    terms, rel, acc = (np.asarray(a) for a in _timing_metrics(model, x1, cond, tg, stats))
    out = {f"loss/{n}": float(terms[:, j].mean()) for j, n in enumerate(ts.TERMS2)}
    out["loss/total"] = float((terms @ np.asarray(ts.WEIGHTS2)).mean())
    out["h_rel_err_median"] = float(np.median(rel))
    out["grip_acc"] = float(acc.mean())
    return out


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

    run = wandb.init(project=cfg["wandb_project"], name=run_dir.name, id=cfg["wandb_id"], resume="allow", config=cfg,
                     dir=str(run_dir), mode=mode)
    run.define_metric("trainer/step")
    for prefix in ("train/*", "val/*", "trainset/*"):
        run.define_metric(prefix, step_metric="trainer/step")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_two_stage.json")
    ap.add_argument("--stage", choices=["pose", "timing"], required=True)
    ap.add_argument("--run", required=True, help="run directory, e.g. checkpoints/h36_pose")
    ap.add_argument("--windows", help="window file (overrides the config)")
    for k in ("steps", "block_steps", "n_evals"):
        ap.add_argument("--" + k.replace("_", "-"), type=int, help=f"stage {k} (overrides the config)")
    for k in ("lr", "dropout"):
        ap.add_argument("--" + k, type=float, help=f"stage {k} (overrides the config)")
    ap.add_argument("--pose-jitter", type=float, help="timing pose noise std as a fraction of the Stats scales "
                                                       "(overrides the config)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/resume.pkl with the saved config")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    args = ap.parse_args()
    run_dir = Path(args.run)

    # ---- config: the saved one on resume, else shared keys plus the stage block, then flags
    if args.resume:
        cfg = json.loads((run_dir / "config.json").read_text())
        if cfg["stage"] != args.stage:
            raise SystemExit(f"{run_dir} is a {cfg['stage']} run, not {args.stage}")
    else:
        if (run_dir / "config.json").exists():
            raise SystemExit(f"{run_dir} already has a run; pass --resume or choose a new --run")
        file_cfg = json.loads(Path(args.config).read_text())
        cfg = {k: v for k, v in file_cfg.items() if k not in ("pose", "timing")} | file_cfg[args.stage]
        cfg["stage"] = args.stage
        if args.windows:
            cfg["windows"] = args.windows
        for k in ("steps", "block_steps", "n_evals", "lr", "dropout", "pose_jitter"):
            if getattr(args, k) is not None:
                cfg[k] = getattr(args, k)
    n_blocks = cfg["steps"] // cfg["block_steps"]
    blocks_per_eval = n_blocks // cfg["n_evals"]
    if n_blocks * cfg["block_steps"] != cfg["steps"] or blocks_per_eval * cfg["n_evals"] != n_blocks:
        raise SystemExit("steps must be a multiple of n_evals * block_steps")

    # ---- data, split, scales
    w = wl.load_windows(cfg["windows"])
    # val_demos returns positions; map them to demo ids (the pilot ids are not 0..n-1).
    demos = np.unique(w["demo"])
    val = demos[wl.val_demos(len(demos), cfg["val_ratio"], cfg["split_seed"])]
    tr_idx, va_idx = wl.split(w, val)
    if args.resume:
        stats, saved_val = wl.load_stats(run_dir / "stats.json", cls=ts.Stats)
        if not np.array_equal(saved_val, val):
            raise SystemExit("the validation demos differ from stats.json")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        wl.save_stats(run_dir / "stats.json", ts.fit_stats({k: v[tr_idx] for k, v in w.items()}), val)
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=ts.Stats)
    cond = ts.make_cond(w, stats)
    data = jax.device_put((ts.target_poses(w), ts.target_timing(w), cond))
    probes = {"val": Probe(va_idx, cfg["bin_draws"], 1), "trainset": Probe(tr_idx, cfg["bin_draws"], 2)}
    if not args.resume:
        # Rest-start windows need the executor timing with command i at t = 0.05 (i + 1); older window files lack the key.
        with h5py.File(cfg["windows"], "r") as f:
            rest_start = bool(json.loads(f.attrs["settings"]).get("rest_start", False))
        cfg.update({"rest_start": rest_start, "val_demos": val.tolist(), "n_train_windows": len(tr_idx), "n_val_windows": len(va_idx),
                    "wandb_id": secrets.token_hex(4)})
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"stage {args.stage}; validation demos {val.tolist()}; {len(tr_idx)} training and {len(va_idx)} "
          f"validation windows", flush=True)

    # ---- model, optimizer, loss
    net = PoseRFM if args.stage == "pose" else TimingGripperNet
    model = net(nnx.Rngs(params=cfg["seed"], dropout=cfg["seed"] + 1), dropout=cfg["dropout"])
    ema_model = net(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
    ema_model.eval()
    tr_dev = jnp.asarray(tr_idx)
    terms_names = ts.TERMS1 if args.stage == "pose" else ts.TERMS2
    weights = jnp.ones(len(ts.TERMS1)) if args.stage == "pose" else jnp.asarray(ts.WEIGHTS2)
    # Older runs have no pose_jitter key; they trained without jitter.
    jitter = cfg.get("pose_jitter", 0.0)

    def loss_fn(m, key):
        ki, k0, kt = jax.random.split(key, 3)
        # Batch indices are drawn inside the scan from the training windows on the device.
        idx = tr_dev[jax.random.randint(ki, (cfg["batch"],), 0, tr_dev.shape[0])]
        x1, tg, c = wl.take(data, idx)
        if args.stage == "pose":
            x0 = ts.sample_prior(k0, c.q0_pos, c.q0_rot, stats)
            terms = ts.loss1(m, x0, x1, jax.random.uniform(kt, (cfg["batch"],)), c, stats).mean(0)
        else:
            # Noisy poses stand in for Stage 1 samples; the probes keep the exact poses.
            if jitter > 0:
                x1 = ts.jitter_poses(k0, x1, jitter * stats.pos_scale, jitter * stats.rot_scale)
            terms = ts.loss2(m, x1, c, tg, stats).mean(0)
        return terms @ weights, terms

    _, carry, run_block, schedule = make_block(
        model, loss_fn, cfg["steps"], cfg["lr"], cfg["warmup"], tuple(cfg["betas"]), cfg["weight_decay"],
        cfg["ema_power"], cfg["ema_max"], wd_mask=decay_mask)
    start = 0
    if args.resume:
        carry, start = load_resume(run_dir / "resume.pkl", carry)
        # metrics.jsonl gets a record every block; drop the blocks after the last saved state.
        path, last = run_dir / "metrics.jsonl", start * cfg["block_steps"]
        keep = [line for line in path.read_text().splitlines() if json.loads(line)["trainer/step"] <= last]
        path.write_text("".join(line + "\n" for line in keep))
        print(f"resumed after block {start} (step {last})", flush=True)
    wb = init_wandb(cfg, run_dir, args.wandb)
    key = jax.random.PRNGKey(cfg["seed"] + 2)
    log = open(run_dir / "train_log.txt", "a")
    t_last = time.time()

    for b in range(start, n_blocks):
        carry, (loss, aux) = run_block(carry, jax.random.split(jax.random.fold_in(key, b), cfg["block_steps"]))
        loss, aux = np.asarray(loss), np.asarray(aux)
        step = (b + 1) * cfg["block_steps"]
        dt = time.time() - t_last
        t_last = time.time()
        rec = {"trainer/step": step, "train/loss": float(loss.mean()), "train/lr": float(schedule(step)),
               "train/step_time_ms": 1e3 * dt / cfg["block_steps"],
               **{f"train/{n}": float(a) for n, a in zip(terms_names, aux.mean(0))}}
        line = (f"block {b} step {step} loss {rec['train/loss']:.4f} "
                + " ".join(f"{n} {rec['train/' + n]:.4f}" for n in terms_names)
                + f" lr {rec['train/lr']:.2e} {rec['train/step_time_ms']:.1f} ms/step")
        if (b + 1) % blocks_per_eval == 0:
            nnx.update(ema_model, carry[1])
            for name, probe in probes.items():
                rec.update({f"{name}/{k}": v for k, v in offline_metrics(args.stage, ema_model, data, stats,
                                                                         probe).items()})
            save_checkpoint(run_dir, jax.device_get(carry[1]), name=f"ema_{step:07d}.pkl")
            save_resume(run_dir / "resume.pkl", carry, b + 1)
            line += f" | val loss {rec['val/loss/total']:.4f} trainset loss {rec['trainset/loss/total']:.4f}"
            t_last = time.time()
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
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
