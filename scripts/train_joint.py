"""Train the joint RFM policy (plan.md 12): one flow over poses, log-durations and the spline gripper channel.
The config key "arch" picks H41 (JointRFM, default), H45 (SegmentRFM, docs/h45_architecture.md) or H48 "unet"
(SegmentUNet, docs/unet_implementation_plan.md).

Run from the repo root:
    uv run python scripts/train_joint.py --run checkpoints/h41_joint
    uv run python scripts/train_joint.py --config configs/tool_hang_h45.json --run checkpoints/h45
    uv run python scripts/train_joint.py --config configs/tool_hang_h45.json --run checkpoints/h47_handle --handle-rfm
    uv run python scripts/train_joint.py --run checkpoints/h41_pilot --windows data/robomimic/datasets/tool_hang/ph/windows_K3_c2.50_g5_rest_pilot_joint.hdf5 \
        --steps 20000 --block-steps 500 --n-evals 20 --wandb disabled
    uv run python scripts/train_joint.py --config configs/tool_hang_h45.json --run checkpoints/h47_s1 --seed 1
    uv run python scripts/train_joint.py --run checkpoints/h41_joint --resume   # continue after a stop
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import secrets
import time
from functools import partial
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.fitting import gripper
from bezier_rfm.flow_matching import h45
from bezier_rfm.flow_matching import joint as jt
from bezier_rfm.manifolds import pose
from bezier_rfm.models.joint import JointRFM, SegmentRFM
from bezier_rfm.models.unet import SegmentUNet
from bezier_rfm.training import decay_mask, make_block, save_checkpoint
from train import init_wandb, load_resume, save_resume
from train_two_stage import Probe

N_BIN = 10
K = jt.K


def build(cfg, rngs):
    """Pick the flow module and build the network of a run's architecture.

    Args:
        cfg (dict): Run config; "arch" is "h41" (default), "h45" or "unet".
        rngs (nnx.Rngs): Keys with streams params and dropout.

    Returns:
        tuple: Flow module (joint or h45) and the network (JointRFM, SegmentRFM or SegmentUNet).
    """
    if cfg.get("arch", "h41") == "h45":
        return h45, SegmentRFM(rngs, seg_dim=22 if cfg.get("handle_rfm", False) else 19, depth=cfg.get("depth", 8),
                               dropout=cfg["dropout"], causal=cfg["causal"], film_y=cfg.get("film_y", True))
    if cfg.get("arch") == "unet":
        return h45, SegmentUNet(rngs, seg_dim=22 if cfg.get("handle_rfm", False) else 19,
                                down_dims=tuple(cfg.get("down_dims", (256, 512, 1024))),
                                kernel_size=cfg.get("kernel_size", 5))
    return jt, JointRFM(rngs, dropout=cfg["dropout"])


@partial(jax.jit, static_argnames="mod")
def _terms(model, x1, cond, t, key, stats, mod):
    return mod.loss(model, mod.sample_prior(key, cond, stats), x1, t, cond, stats)


@partial(jax.jit, static_argnames=("nfe", "mod"))
def _sample(model, cond, key, stats, nfe, mod):
    x = mod.sample(model, mod.sample_prior(key, cond, stats), cond, stats, nfe)
    return mod.to_joint(x), mod.durations(x, stats)


def sample_metrics(mod, model, x1, cond, stats, key, nfe):
    """Compare samples with the ground-truth windows: poses, durations, replan velocity and the 20 Hz gripper channel.

    Args:
        mod (module): Flow module, joint or h45.
        model (nnx.Module): EMA model in eval mode.
        x1 (State): Ground-truth states of mod.
        cond (Cond): Conditioning inputs of mod.
        stats (Stats): Scales of mod.
        key (jax.Array): Prior key.
        nfe (int): Sampler steps.

    Returns:
        dict: Scalar metrics.
    """
    xs, h = jax.device_get(_sample(model, cond, key, stats, nfe, mod))
    x1, cond = jax.device_get((jax.jit(mod.to_joint)(x1), cond))
    h_gt = np.exp(x1.y)
    dp = np.linalg.norm(xs.pos - x1.pos, axis=-1)
    ang = np.linalg.norm(np.asarray(pose.rot_log(np.swapaxes(x1.rot, -1, -2) @ xs.rot)), axis=-1)
    ratio = np.abs(np.diff(np.log(h), axis=1) - np.diff(x1.y, axis=1))
    # Linear velocity at knot 1, handed to the next call: 3 (H_1 - q_1) / h_2.
    vel = lambda x, hh: 3 * (x.pos[:, K] - x.pos[:, 0]) / hh[:, 1:2]
    v_err = np.linalg.norm(vel(xs, h) - vel(x1, h_gt), axis=-1)
    acc, acc_switch = [], []
    for i in range(len(h)):
        t = np.arange(0.0, h_gt[i].sum(), 0.05)
        g0, gv0 = cond.g0[i], cond.gv0[i]
        ref = gripper.decode(np.r_[g0, x1.g[i]], np.r_[g0 + h_gt[i, 0] / 3 * gv0, x1.big_g[i]], h_gt[i], t) > 0
        # The sampled channel ends at sum(h); after that it holds its last value.
        out = gripper.decode(np.r_[g0, xs.g[i]], np.r_[g0 + h[i, 0] / 3 * gv0, xs.big_g[i]], h[i],
                             np.minimum(t, h[i].sum())) > 0
        acc.append(np.mean(out == ref))
        if ref.any() != ref.all():
            acc_switch.append(acc[-1])
    return {"sample/knot_pos_mm": float(1e3 * np.median(dp[:, :K])), "sample/handle_pos_mm": float(1e3 * np.median(dp[:, K:])),
            "sample/knot_rot_deg": float(np.degrees(np.median(ang[:, :K]))),
            "sample/h_rel_err_median": float(np.median(np.abs(h / h_gt - 1))),
            "sample/ratio_err_median": float(np.median(ratio)), "sample/replan_vel_err_median": float(np.median(v_err)),
            "sample/grip_acc": float(np.mean(acc)),
            "sample/grip_acc_switch": float(np.mean(acc_switch)) if acc_switch else float("nan")}


def offline_metrics(mod, model, data, stats, probe, sample_rows, nfe):
    """Compute the loss per term and per flow-time bin on a probe, and the sample metrics on fixed windows.

    Args:
        mod (module): Flow module, joint or h45.
        model (nnx.Module): EMA model in eval mode.
        data (tuple): Device targets (State) and conditioning (Cond) of all windows, of mod.
        stats (Stats): Scales of mod.
        probe (Probe): Fixed windows and flow times.
        sample_rows (jnp.ndarray): Windows of the sample metrics, shape (n,).
        nfe (int): Sampler steps.

    Returns:
        dict: Scalar metrics.
    """
    x1, cond = wl.take(data, probe.rows)
    terms = np.asarray(_terms(model, x1, cond, probe.t, probe.key, stats, mod))
    weights = np.asarray(mod.LOSS_WEIGHTS)
    bins = np.minimum((np.asarray(probe.t) * N_BIN).astype(int), N_BIN - 1)
    out = {f"loss/{n}": float(terms[:, j].mean()) for j, n in enumerate(mod.TERMS)}
    out["loss/total"] = float((terms * weights).sum(1).mean())
    for b in range(N_BIN):
        out[f"loss_bin{b}/total"] = float((terms[bins == b] * weights).sum(1).mean())
    x1, cond = wl.take(data, sample_rows)
    return out | sample_metrics(mod, model, x1, cond, stats, probe.key, nfe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_joint.json")
    ap.add_argument("--run", required=True, help="run directory, e.g. checkpoints/h41_joint")
    ap.add_argument("--windows", help="joint window file (overrides the config)")
    for k in ("steps", "block_steps", "n_evals", "depth", "seed"):
        ap.add_argument("--" + k.replace("_", "-"), type=int, help=f"{k} (overrides the config)")
    for k in ("lr", "weight_decay", "dropout"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, help=f"{k} (overrides the config)")
    ap.add_argument("--handle-rfm", action="store_true", help="H45: world-frame handle RFM (overrides the config)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/resume.pkl with the saved config")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    args = ap.parse_args()
    run_dir = Path(args.run)

    if args.resume:
        cfg = json.loads((run_dir / "config.json").read_text())
    else:
        if (run_dir / "config.json").exists():
            raise SystemExit(f"{run_dir} already has a run; pass --resume or choose a new --run")
        cfg = json.loads(Path(args.config).read_text())
        if args.windows:
            cfg["windows"] = args.windows
        for k in ("steps", "block_steps", "n_evals", "depth", "seed", "lr", "weight_decay", "dropout"):
            if getattr(args, k) is not None:
                cfg[k] = getattr(args, k)
        if args.handle_rfm:
            cfg["handle_rfm"] = True
    n_blocks = cfg["steps"] // cfg["block_steps"]
    blocks_per_eval = n_blocks // cfg["n_evals"]
    if n_blocks * cfg["block_steps"] != cfg["steps"] or blocks_per_eval * cfg["n_evals"] != n_blocks:
        raise SystemExit("steps must be a multiple of n_evals * block_steps")

    # ---- data, split, scales
    mod, model = build(cfg, nnx.Rngs(params=cfg["seed"], dropout=cfg["seed"] + 1))
    w = mod.load_windows(cfg["windows"])
    # val_demos returns positions; map them to demo ids (the pilot ids are not 0..n-1).
    demos = np.unique(w["demo"])
    val = demos[wl.val_demos(len(demos), cfg["val_ratio"], cfg["split_seed"])]
    tr_idx, va_idx = wl.split(w, val)
    # The H45 handle mode fixes the target layout and the scales; stats.json then carries it.
    hk = {"handle_rfm": cfg.get("handle_rfm", False)} if mod is h45 else {}
    if args.resume:
        stats, saved_val = wl.load_stats(run_dir / "stats.json", cls=mod.Stats)
        if not np.array_equal(saved_val, val):
            raise SystemExit("the validation demos differ from stats.json")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        wl.save_stats(run_dir / "stats.json", mod.fit_stats({k: v[tr_idx] for k, v in w.items()}, **hk), val)
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=mod.Stats)
    data = jax.device_put((mod.target_state(w, **hk), mod.make_cond(w, stats)))
    probes = {"val": Probe(va_idx, cfg["bin_draws"], 1), "trainset": Probe(tr_idx, cfg["bin_draws"], 2)}
    sample_rows = {"val": probes["val"].rows[:cfg["sample_draws"]], "trainset": probes["trainset"].rows[:cfg["sample_draws"]]}
    if not args.resume:
        # Rest-start windows need the executor timing with command i at t = 0.05 (i + 1).
        with h5py.File(cfg["windows"], "r") as f:
            rest_start = bool(json.loads(f.attrs["settings"]).get("rest_start", False))
        cfg.update({"rest_start": rest_start, "val_demos": val.tolist(), "n_train_windows": len(tr_idx),
                    "n_val_windows": len(va_idx), "wandb_id": secrets.token_hex(4)})
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"validation demos {val.tolist()}; {len(tr_idx)} training and {len(va_idx)} validation windows", flush=True)

    # ---- model, optimizer, loss
    _, ema_model = build(cfg, nnx.Rngs(params=0, dropout=0))
    ema_model.eval()
    tr_dev = jnp.asarray(tr_idx)

    def loss_fn(m, key):
        ki, k0, kt, kj = jax.random.split(key, 4)
        # Batch indices are drawn inside the scan from the training windows on the device.
        idx = tr_dev[jax.random.randint(ki, (cfg["batch"],), 0, tr_dev.shape[0])]
        x1, c = wl.take(data, idx)
        if mod is h45:
            # Jitter only the start token the network sees; prior, targets and validation stay exact.
            c = h45.jitter_cond(kj, c, stats, cfg["jitter_pos"], cfg["jitter_rot"], cfg["jitter_vel"])
        terms = mod.loss(m, mod.sample_prior(k0, c, stats), x1, jax.random.uniform(kt, (cfg["batch"],)), c, stats).mean(0)
        return jnp.sum(terms * mod.LOSS_WEIGHTS), terms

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
               **{f"train/{n}": float(a) for n, a in zip(mod.TERMS, aux.mean(0))}}
        line = (f"block {b} step {step} loss {rec['train/loss']:.4f} "
                + " ".join(f"{n} {rec['train/' + n]:.4f}" for n in mod.TERMS)
                + f" lr {rec['train/lr']:.2e} {rec['train/step_time_ms']:.1f} ms/step")
        if (b + 1) % blocks_per_eval == 0:
            nnx.update(ema_model, carry[1])
            for name, probe in probes.items():
                rec.update({f"{name}/{k}": v for k, v in offline_metrics(mod, ema_model, data, stats, probe,
                                                                         sample_rows[name], cfg["nfe"]).items()})
            save_checkpoint(run_dir, jax.device_get(carry[1]), name=f"ema_{step:07d}.pkl")
            save_resume(run_dir / "resume.pkl", carry, b + 1)
            line += (f" | val loss {rec['val/loss/total']:.4f} grip_acc {rec['val/sample/grip_acc']:.3f} "
                     f"h_err {rec['val/sample/h_rel_err_median']:.3f} trainset loss {rec['trainset/loss/total']:.4f}")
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
