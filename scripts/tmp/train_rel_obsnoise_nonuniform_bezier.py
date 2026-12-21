"""H65: train the relative-pose non-uniform Bézier RFM-T (H64) with per-dimension Gaussian noise on the conditioning
observations: alpha * std of each normalized obs dimension, one draw shared by both frames (docs/tool_hang/tmp/relative_pose_plan.md).
Targets stay exact: the relative tokens are built from the clean obs in the loader, and the probes use clean obs.

Run from the repo root:
    uv run python scripts/tmp/train_rel_obsnoise_nonuniform_bezier.py --run checkpoints/nonuniform_local_tau0_wlowtau_rel_obsnoise           # full run
    uv run python scripts/tmp/train_rel_obsnoise_nonuniform_bezier.py --run checkpoints/nonuniform_local_tau0_wlowtau_rel_obsnoise --resume  # continue
    uv run python scripts/tmp/train_rel_obsnoise_nonuniform_bezier.py --run checkpoints/rel_obsnoise_smoke --demos 0 17 53 --steps 2000 --n-evals 2 --block-steps 100 --wandb disabled
Evaluate with scripts/tmp/eval_rel_nonuniform_bezier.py (stats.json has the same layout as H64).
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rel_bezier as rb
from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets.demos import load_obs
from bezier_rfm.datasets.split import load_stats, save_stats, val_demos
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import ANGLE_BINS, decay_mask, init_wandb, load_resume, make_block, save_checkpoint, save_resume, take


class Probe:
    """Fixed windows, flow times and prior draws for the offline loss and the sampled timing metrics of one window set."""

    def __init__(self, idx, n, n_sample, seed, rot_scale, valid_mask=None):
        """Draw the fixed probe of a set.

        Args:
            idx (np.ndarray): Window indices of the set.
            n (int): Number of loss draws.
            n_sample (int): Number of sampled windows.
            seed (int): Seed of the fixed choice.
            rot_scale (float): Rotation scale s_r in rad.
            valid_mask (np.ndarray | None): Valid tokens of all windows, shape (N, T_P) bool; None means all.
        """
        rng = np.random.default_rng(seed)
        rows = rng.choice(idx, n)
        self.rows = jnp.asarray(rows)
        self.mask = None if valid_mask is None else valid_mask[rows]
        # Stratified flow times: every tenth of [0, 1] gets n / 10 draws.
        self.t = jnp.asarray((np.arange(n) % 10 + rng.random(n)) / 10, jnp.float32)
        self.x0 = rb.sample_prior(jax.random.PRNGKey(seed + 100), n, rot_scale)
        self.sample_rows = rng.choice(idx, n_sample, replace=False) if n_sample < len(idx) else np.asarray(idx)
        self.sample_x0 = rb.sample_prior(jax.random.PRNGKey(seed + 200), len(self.sample_rows), rot_scale)
        self.sample_mask = np.ones((len(self.sample_rows), nub.T_P), bool) if valid_mask is None else valid_mask[self.sample_rows]


@jax.jit
def _probe_se(model, x0, x1, t, obs, rot_scale):
    xt, u = rb.geodesic(x0, x1, t, rot_scale)
    # Angles in physical rad: the rotation target is omega / s_r.
    return (model(nub.encode(xt), obs, t) - u) ** 2, rot_scale * jnp.linalg.norm(u[..., 3:6], axis=-1)


_probe_sample = jax.jit(rb.sample, static_argnums=3)


def offline_loss(model, data, probe, weights, rot_scale):
    """Compute the term MSEs, their weighted total and the rotation MSE per angle bin on a probe.

    Args:
        model (nnx.Module): EMA model in eval mode.
        data (tuple): Device targets (NonUniformState) and observations (N, 2, 53) of all windows.
        probe (Probe): Fixed windows, flow times and prior draws.
        weights (np.ndarray): Term weights in TERMS order, shape (4,).
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        dict: Scalar losses.
    """
    x1, obs = data
    se, theta = (np.asarray(a) for a in _probe_se(model, probe.x0, take(x1, probe.rows), probe.t, obs[probe.rows], rot_scale))
    if probe.mask is None:
        # tau of token 1 is always 0, so it is left out of the tau MSE.
        tau_tokens = np.arange(nub.T_P) != 1
        terms = np.array([se[..., 0:3].mean(), se[..., 3:6].mean(), se[..., 6].mean(), se[:, tau_tokens, 7].mean()])
        valid = np.ones(theta.shape, bool)
    else:
        # Mean over the valid tokens of the probe; masked suffix tokens have no target.
        valid = probe.mask
        tau_valid = valid & (np.arange(nub.T_P) != 1)
        terms = np.array([se[valid, 0:3].mean(), se[valid, 3:6].mean(), se[valid, 6].mean(), se[tau_valid, 7].mean()])
    out = {f"loss/{name}": float(v) for name, v in zip(nub.TERMS, terms)}
    out["loss/total"] = float(terms @ weights)
    rot = se[..., 3:6].mean(-1)
    for name, lo, hi in ANGLE_BINS:
        m = (theta >= lo) & (theta < hi) & valid
        # The localized prior leaves the high-angle bins empty; skip them rather than log NaN.
        if m.any():
            out[f"rot_bin/{name}"] = float(rot[m].mean())
    return out


def sampled_timing(model, obs, tau_true, probe, stats, nfe):
    """Sample windows and compare their times with the ground truth.

    Args:
        model (nnx.Module): EMA model in eval mode.
        obs (jnp.ndarray): Normalized observations of all windows, shape (N, 2, 53).
        tau_true (np.ndarray): Ground-truth tau in s of all windows, shape (N, T_P).
        probe (Probe): Fixed sampled windows and prior draws.
        stats (RelNonUniformStats): Scales.
        nfe (int): Sampler steps.

    Returns:
        dict: Scalar timing metrics.
    """
    rows = probe.sample_rows
    x = _probe_sample(model, probe.sample_x0, obs[jnp.asarray(rows)], nfe, stats.rot_scale)
    tau = nb.unnormalize_tau(np.asarray(x.tau), stats)
    true = tau_true[rows]
    _, _, n, raw = nb.plan_steps(tau)
    _, _, _, raw_true = nb.plan_steps(true)
    valid = probe.sample_mask
    # Segment k is real when its end knot q[k + 1] (token 2k + 3) is valid.
    seg_valid = valid[:, nb.KNOTS[1:]]
    # Handle-time consistency against the sampled knots: tau(H1[k]) - tau(q[k]) should be (tau(q[k+1]) - tau(q[k])) / 3.
    tq = tau[:, nb.KNOTS]
    e_ht = np.abs(tau[:, nb.HANDLES] - tq[:, :-1] - np.diff(tq, axis=1) / 3.0)
    rel = np.abs(raw - raw_true) / np.where(seg_valid, raw_true, 1.0)
    out = {"timing/tau_mae_s": float(np.abs(tau - true)[valid].mean()), "timing/handle_time_mae_s": float(e_ht[seg_valid].mean()),
           "timing/h_nonpos_frac": float(np.mean(raw <= 0.0)), "timing/h_floor_frac": float(np.mean(raw < nb.H_FLOOR)),
           "timing/steps_per_call": float(n.mean())}
    out.update({f"timing/h{k}_rel_err": float(rel[seg_valid[:, k], k].mean()) for k in range(nb.K)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_local_tau0_c15_lowtau_rel_obsnoise.json")
    ap.add_argument("--run", required=True, help="run directory, e.g. checkpoints/nonuniform_local_tau0_wlowtau_rel")
    ap.add_argument("--steps", type=int, help="gradient steps (overrides the config)")
    ap.add_argument("--n-evals", type=int, help="evaluation points (overrides the config)")
    ap.add_argument("--block-steps", type=int, help="steps per jitted block (overrides the config)")
    ap.add_argument("--fits-dir", help="fit directory (overrides the config)")
    ap.add_argument("--obs-noise-alpha", type=float, help="noise std as a fraction of each obs dim's std (overrides the config)")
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
        for k in ("steps", "n_evals", "block_steps", "fits_dir", "demos", "obs_noise_alpha"):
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
    obs = load_obs(cfg["data"], demo_ids)
    w = rb.load_rel_windows(Path(cfg["fits_dir"]), obs, demo_ids)
    # Tail-free windows mask their post-end suffix tokens; all-True masks keep the unmasked loss path.
    use_valid_mask = bool(not np.all(w["valid_mask"]))
    valid_mask = w["valid_mask"] if use_valid_mask else None
    cfg.setdefault("loss_weights", nub.WEIGHTS.tolist())
    weights = np.asarray(cfg["loss_weights"], np.float32)
    if weights.shape != (len(nub.TERMS),) or (weights < 0).any() or weights.sum() <= 0:
        raise SystemExit(f"loss_weights must be {len(nub.TERMS)} non-negative values with a positive sum")
    val = val_demos(n_demos, cfg["val_ratio"], cfg["split_seed"])
    if args.resume:
        stats, saved_val = load_stats(run_dir / "stats.json", cls=rb.RelNonUniformStats)
        if not np.array_equal(saved_val, val):
            raise SystemExit("the validation demos differ from stats.json")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_stats(run_dir / "stats.json", rb.fit_rel_stats(obs, w), val)
        stats, _ = load_stats(run_dir / "stats.json", cls=rb.RelNonUniformStats)
    ch = rb.normalize_rel(w, stats)
    # Noise std per normalized obs dim, from the same demos as obs_scale; kept apart from stats.json, which eval reads.
    if args.resume:
        obs_noise = np.asarray(json.loads((run_dir / "obs_noise.json").read_text())["noise_std"], np.float32)
    else:
        obs_std = np.concatenate(obs).std(0) / float(stats.obs_scale)
        obs_noise = (cfg["obs_noise_alpha"] * obs_std).astype(np.float32)
        (run_dir / "obs_noise.json").write_text(json.dumps({"alpha": cfg["obs_noise_alpha"], "obs_std": obs_std.tolist(),
                                                            "noise_std": obs_noise.tolist()}, indent=1))
    obs_noise_dev = jnp.asarray(obs_noise)
    s_r = stats.rot_scale
    is_val = np.isin(ch["demo"], val)
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    data = jax.device_put((nub.NonUniformState(ch["pos"], ch["rot"], ch["grip"], ch["tau"]), ch["obs"]))
    # A demo subset without validation demos (local smoke test) has no val probe.
    probes = {name: Probe(idx, cfg["probe_draws"], cfg["probe_sample_draws"], seed, s_r, valid_mask)
              for name, idx, seed in (("val", va_idx, 1), ("trainset", tr_idx, 2)) if len(idx)}
    if not args.resume:
        cfg.update({"val_demos": val.tolist(), "n_train_chunks": len(tr_idx), "n_val_chunks": len(va_idx),
                    "wandb_id": secrets.token_hex(4), "use_valid_mask": use_valid_mask})
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"validation demos {val.tolist()}; {len(tr_idx)} training and {len(va_idx)} validation windows; "
          f"loss weights {cfg['loss_weights']}, valid mask {use_valid_mask}; pos_scale {1e3 * np.asarray(stats.pos_scale)} mm, "
          f"rot_scale {np.degrees(float(s_r)):.3f} deg; obs noise alpha {cfg['obs_noise_alpha']}: eef_pos "
          f"{1e3 * float(stats.obs_scale) * obs_noise[rb.EEF_POS]} mm, gripper_qpos {1e3 * float(stats.obs_scale) * obs_noise[51:53]} mm",
          flush=True)

    # ---- model, optimizer, loss
    def build(rngs):
        return ChunkTransformer(rngs, tok_in=11, tok_out=8, t_p=cfg["t_p"], dropout=cfg["dropout"])

    model = build(nnx.Rngs(params=cfg["seed"], dropout=cfg["seed"] + 1))
    ema_model = build(nnx.Rngs(params=0, dropout=0))
    ema_model.eval()
    tr_dev = jnp.asarray(tr_idx)
    x1_all, obs_all = data
    mask_all = None if valid_mask is None else jax.device_put(valid_mask)

    def loss_fn(m, key):
        ki, k0, kt = jax.random.split(key, 3)
        # Batch indices are drawn inside the scan from the training windows on the device.
        idx = tr_dev[jax.random.randint(ki, (cfg["batch"],), 0, tr_dev.shape[0])]
        x0 = rb.sample_prior(k0, cfg["batch"], s_r)
        vm = None if mask_all is None else mask_all[idx]
        # One draw per window, shared by both frames, so obs[:, 1] - obs[:, 0] gets no fake velocity. fold_in keeps the
        # batch, prior and flow-time draws of the H64 run, so alpha = 0 reproduces it.
        eps = obs_noise_dev * jax.random.normal(jax.random.fold_in(key, 3), (cfg["batch"], obs_noise_dev.shape[0]))
        obs_b = obs_all[idx] + eps[:, None, :]
        terms, theta = rb.loss(m, x0, take(x1_all, idx), jax.random.uniform(kt, (cfg["batch"],)), obs_b, s_r, vm)
        terms = terms.mean(0)
        near_pi = theta > np.pi - 1e-2
        if vm is None:
            theta_stats = jnp.stack([theta.max(), jnp.mean(near_pi)])
        else:
            theta_stats = jnp.stack([jnp.where(vm, theta, 0.0).max(), (near_pi & vm).sum() / vm.sum()])
        aux = jnp.concatenate([terms, theta_stats])
        return terms @ weights, aux

    _, carry, run_block, schedule = make_block(
        model, loss_fn, cfg["steps"], cfg["lr"], cfg["warmup"], tuple(cfg["betas"]), cfg["weight_decay"],
        cfg["ema_power"], cfg["ema_max"], wd_mask=decay_mask)
    start = 0
    if args.resume:
        carry, start = load_resume(run_dir / "resume.pkl", carry)
        print(f"resumed after block {start} (step {start * cfg['block_steps']})", flush=True)
    wb = init_wandb(cfg, run_dir, args.wandb)
    if wb is not None:
        wb.define_metric("val_timing/*", step_metric="trainer/step")
        wb.define_metric("trainset_timing/*", step_metric="trainer/step")
    key = jax.random.PRNGKey(cfg["seed"] + 2)
    log = open(run_dir / "train_log.txt", "a")
    if start == 0:
        # Term losses of the initial weights, so the channel balance under the scaled targets is visible.
        nnx.update(ema_model, carry[1])
        rec = {"trainer/step": 0}
        for name, probe in probes.items():
            rec.update({f"{name}/{k}": v for k, v in offline_loss(ema_model, data, probe, weights, s_r).items()})
        line = "init " + " | ".join(f"{name} " + " ".join(f"{n} {rec[f'{name}/loss/{n}']:.4f}" for n in nub.TERMS)
                                    for name in probes)
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if wb is not None:
            wb.log(rec)
        print(line, flush=True)
        log.write(line + "\n")
    t_last = time.time()
    n_terms = len(nub.TERMS)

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
               **{f"train/{n}": float(a) for n, a in zip(nub.TERMS, aux[:, :n_terms].mean(0))},
               "train/max_theta": float(aux[:, n_terms].max()), "train/frac_near_pi": float(aux[:, n_terms + 1].mean()),
               "train/step_time_ms": 1e3 * dt / cfg["block_steps"],
               "train/peak_mem_gb": mem.get("peak_bytes_in_use", 0) / 1e9}
        line = (f"block {b} step {step} loss {rec['train/loss']:.4f} "
                + " ".join(f"{n} {rec['train/' + n]:.4f}" for n in nub.TERMS)
                + f" max_theta {rec['train/max_theta']:.5f} near_pi {rec['train/frac_near_pi']:.4f}"
                + f" lr {rec['train/lr']:.2e} {rec['train/step_time_ms']:.1f} ms/step peak {rec['train/peak_mem_gb']:.2f} GB")
        if (b + 1) % blocks_per_eval == 0:
            ema = carry[1]
            nnx.update(ema_model, ema)
            t0 = time.time()
            for name, probe in probes.items():
                rec.update({f"{name}/{k}": v for k, v in offline_loss(ema_model, data, probe, weights, s_r).items()})
                rec.update({f"{name}_{k}": v for k, v in
                            sampled_timing(ema_model, obs_all, w["tau"], probe, stats, cfg["nfe"]).items()})
            save_checkpoint(run_dir, jax.device_get(ema), name=f"ema_{step:07d}.pkl")
            save_resume(run_dir / "resume.pkl", carry, b + 1)
            line += "".join(f" | {name} loss {rec[f'{name}/loss/total']:.4f} tau {rec[f'{name}/loss/tau']:.4f} "
                            f"tau_mae {1e3 * rec[f'{name}_timing/tau_mae_s']:.1f} ms h rel "
                            + " ".join(f"{rec[f'{name}_timing/h{k}_rel_err']:.3f}" for k in range(nb.K))
                            + f" steps/call {rec[f'{name}_timing/steps_per_call']:.2f}"
                            + f" h<=0 {rec[f'{name}_timing/h_nonpos_frac']:.4f}" for name in probes)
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
