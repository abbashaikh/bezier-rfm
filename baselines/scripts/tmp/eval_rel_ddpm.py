"""Evaluate relative-pose Euclidean DDPM DP-T EMA checkpoints with closed-loop Tool Hang rollouts, with cross-chunk c0
and jerk diagnostics (docs/tool_hang/tmp/relative_baselines_plan.md §2A, §2 Evaluation Metrics).

Run from the repo root, next to baselines/scripts/tmp/train_rel_ddpm.py (same --run):
    uv run python baselines/scripts/tmp/eval_rel_ddpm.py --run checkpoints/dp-t_rel --watch            # DDIM10, each new checkpoint until the last
    uv run python baselines/scripts/tmp/eval_rel_ddpm.py --run checkpoints/dp-t_rel --steps 1900000    # one checkpoint
    uv run python baselines/scripts/tmp/eval_rel_ddpm.py --run checkpoints/dp-t_rel --ddim-steps 0 --wandb disabled   # DDPM100, to eval_ddpm100.jsonl
    uv run python baselines/scripts/tmp/eval_rel_ddpm.py --run checkpoints/dp-t_rel --max-steps 1000 --wandb disabled # to eval_steps1000.jsonl
    uv run python baselines/scripts/tmp/eval_rel_ddpm.py --run checkpoints/dp-t_rel --summary          # Best and Last-10 of the saved results
The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import rel_common as rc
from bezier_rfm.datasets.split import load_stats
from baselines.dp_t import ddpm
from bezier_rfm.eval.metrics import init_wandb_eval, summary
from bezier_rfm.eval.rollout import rollout
from baselines.dp_t.time_emb import DPChunkTransformer
from bezier_rfm.training import load_params
from eval_chunk import ROOT, ChunkExecutor


def make_policy(model, stats, sched, ddim_steps, key, log):
    """Build the rollout policy: one sampled chunk per request, plus a log of inference times.

    Args:
        model (nnx.Module): EMA model in eval mode.
        stats (rc.RelDPStats): Scales from stats.json.
        sched (ddpm.Schedule): Schedule.
        ddim_steps (int): DDIM steps; None for DDPM over all K steps.
        key (jax.Array): PRNG key of the noise draws.
        log (dict): Filled with the absolute actions (T_P, 7) of each chunk keyed by (demo, call).

    Returns:
        tuple: policy(requests) -> list of {"actions": (T_P, 7)}, and the list of call times in s.
    """
    @jax.jit
    def run(model, obs, key):
        return ddpm.sample(model, sched, key, obs / stats.obs_scale, ddim_steps)

    times, calls = [], [0]

    def policy(requests):
        raw = np.stack([r["obs"] for r in requests])
        obs = jnp.asarray(raw, jnp.float32)
        t0 = time.perf_counter()
        x = jax.device_get(run(model, obs, jax.random.fold_in(key, calls[0])))
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        # Tokens are relative to the grip-site pose of the latest unnormalized frame; the raw sampled gripper value goes
        # to env.step, as in DP.
        actions = rc.dp_actions(x, raw[:, -1], stats)
        for r, a in zip(requests, actions):
            # Padded requests repeat the last one; keep the first, executed, sample.
            log.setdefault((r["demo"], r["call"]), a)
        return [{"actions": a} for a in actions]

    return policy, times


def evaluate(path, model, stats, sched, args, env_args, ddim_steps):
    """Run all test and training-start episodes for one checkpoint.

    Args:
        path (Path): EMA checkpoint.
        model (nnx.Module): Model with the run's structure.
        stats (rc.RelDPStats): Scales.
        sched (ddpm.Schedule): Schedule.
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).
        ddim_steps (int): DDIM steps; None for DDPM.

    Returns:
        dict: Scalar results of the checkpoint.
    """
    load_params(model, path)
    model.eval()
    log = {}
    policy, times = make_policy(model, stats, sched, ddim_steps, jax.random.PRNGKey(args.seed), log)
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    jobs += [{"demo": f"demo_{i}", "kind": "train"} for i in range(args.n_train)]
    t0 = time.time()
    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, executor_cls=ChunkExecutor)
    diag, eps = rc.chunk_diagnostics(jobs, results, log)
    test = [r["success"] for j, r in zip(jobs, results) if j["kind"] == "test"]
    train = [r["success"] for j, r in zip(jobs, results) if j["kind"] == "train"]
    # The first call of a process includes compilation.
    call_ms = 1e3 * np.array(times[1:] if len(times) > 1 else times)
    return {
        "rollout/success_test": float(np.mean(test)) if test else float("nan"),
        "rollout/success_train": float(np.mean(train)) if train else float("nan"),
        "rollout/inference_ms_median": float(np.median(call_ms)),
        "rollout/inference_ms_max": float(call_ms.max()),
        **diag,
        "rollout/steps_mean": float(np.mean([r["steps"] for r in results])),
        "rollout/calls_mean": float(np.mean([r["calls"] for r in results])),
        "rollout/wall_s": time.time() - t0,
        "episodes": [{"start": j["demo"], "kind": j["kind"], "success": r["success"], "first": r["first_success_step"],
                      "steps": r["steps"], **e} for j, r, e in zip(jobs, results, eps)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run directory")
    ap.add_argument("--steps", type=int, nargs="*", help="checkpoint steps to evaluate (default: all saved)")
    ap.add_argument("--watch", action="store_true", help="wait for new checkpoints until the last one of the run")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between checks in --watch mode")
    ap.add_argument("--summary", action="store_true", help="only print Best and Last-10 of the saved results")
    ap.add_argument("--n-test", type=int, default=50, help="test env seeds from --test-seed")
    ap.add_argument("--test-seed", type=int, default=100000)
    ap.add_argument("--n-train", type=int, default=6, help="training starts demo_0 ... demo_<n-1>")
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--ddim-steps", type=int, help="DDIM sampler steps (default: the run config); 0 for DDPM over all training steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", type=Path, default=ROOT / "low_dim_v15.hdf5", help="demos with the MuJoCo models")
    ap.add_argument("--demos-file", type=Path, default=ROOT / "low_dim_abs.hdf5", help="env_args source")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    args = ap.parse_args()
    run_dir = Path(args.run)
    cfg = json.loads((run_dir / "config.json").read_text())
    ddim_cfg = cfg["ddim_steps"]
    ddim = ddim_cfg if args.ddim_steps is None else args.ddim_steps
    sampler = f"ddim{ddim}" if ddim else f"ddpm{cfg['num_train_timesteps']}"
    ddim_steps = ddim or None
    name = "eval" if ddim == ddim_cfg else f"eval_{sampler}"
    out_file = run_dir / (name + ("" if args.max_steps == 700 else f"_steps{args.max_steps}") + ".jsonl")
    if args.summary:
        summary(out_file)
        return
    if ddim != ddim_cfg and args.wandb != "disabled":
        # The W&B keys have no sampler, so another sampler would overwrite the DDIM curves of the training run.
        ap.error("--ddim-steps other than the config's needs --wandb disabled")
    if args.max_steps != 700 and args.wandb != "disabled":
        ap.error("--max-steps other than 700 needs --wandb disabled")
    stats, _ = load_stats(run_dir / "stats.json", cls=rc.RelDPStats)
    sched = ddpm.make_schedule(cfg["num_train_timesteps"])
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]
    model = DPChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_out=10, dropout=cfg["dropout"])
    done = set()
    if out_file.exists():
        done = {json.loads(line)["step"] for line in out_file.read_text().splitlines()}
    wb = init_wandb_eval(cfg, run_dir, args.wandb)
    last = cfg["steps"]

    while True:
        saved = {int(re.findall(r"\d+", p.name)[0]): p for p in run_dir.glob("ema_*.pkl")}
        todo = sorted(s for s in saved if s not in done and (not args.steps or s in args.steps))
        for step in todo:
            r = evaluate(saved[step], model, stats, sched, args, env_args, ddim_steps)
            r["step"] = step
            r["sampler"] = sampler
            r["max_steps"] = args.max_steps
            with open(out_file, "a") as f:
                f.write(json.dumps(r) + "\n")
            done.add(step)
            print(f"step {step} {sampler}: success test {r['rollout/success_test']:.2f} train {r['rollout/success_train']:.2f} "
                  f"inference {r['rollout/inference_ms_median']:.1f} ms gap {r['rollout/gap_pos_mm_mean']:.2f} mm "
                  f"{r['rollout/gap_rot_deg_mean']:.2f} deg | C0 p95 {r['rollout/c0_pos_mm_p95']:.2f} mm "
                  f"{r['rollout/c0_rot_deg_p95']:.2f} deg C0start p95 {r['rollout/c0start_pos_mm_p95']:.2f} mm "
                  f"{r['rollout/c0start_rot_deg_p95']:.2f} deg | jerk p95 {r['rollout/jerk_pos_p95']:.1f} m/s^3 "
                  f"{r['rollout/jerk_rot_p95']:.1f} rad/s^3 ({r['rollout/wall_s']:.0f} s)", flush=True)
            if wb is not None:
                wb.log({"rollout/train_step": step, **{k: v for k, v in r.items() if k.startswith("rollout/")}})
        if not args.watch or last in done:
            break
        time.sleep(args.poll)
    if wb is not None:
        wb.finish()
    if out_file.exists():
        summary(out_file)


if __name__ == "__main__":
    main()
