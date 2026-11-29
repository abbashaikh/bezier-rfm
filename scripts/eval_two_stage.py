"""Evaluate a pair of two-stage EMA checkpoints (plan.md 11) with closed-loop Tool Hang rollouts.

Run from the repo root:
    uv run python scripts/eval_two_stage.py --pose-run checkpoints/h37_pose --timing-run checkpoints/h37_timing
    uv run python scripts/eval_two_stage.py --pose-run checkpoints/h37_pose --timing-run checkpoints/h37_timing \
        --pose-step 100000 --q 0.3 --wandb disabled
Results are appended to <pose-run>/eval_two_stage.jsonl. The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import re
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.models.two_stage import PoseRFM, TimingGripperNet
from bezier_rfm.training import load_params
from eval import ROOT, init_wandb, tracking_gap


def make_policy(pose_model, timing_model, stats, nfe, q, key):
    """Build the rollout policy: Stage 1 poses, then Stage 2 durations and gripper, plus a log of inference times.

    Args:
        pose_model (nnx.Module): PoseRFM in eval mode.
        timing_model (nnx.Module): TimingGripperNet in eval mode.
        stats (ts.Stats): Scales from stats.json.
        nfe (int): Stage 1 sampler steps.
        q (float): Duration quantile.
        key (jax.Array): PRNG key of the prior draws.

    Returns:
        tuple: policy(requests) -> list of window dicts, and the list of call times in s.
    """
    @jax.jit
    def run(pose_model, timing_model, obs, q0_pos, q0_rot, v0, key):
        cond = ts.make_cond_from(obs, q0_pos, q0_rot, v0, stats)
        x = ts.sample(pose_model, ts.sample_prior(key, q0_pos, q0_rot, stats), cond, stats, nfe)
        h, g = ts.predict_timing(timing_model, x, cond, stats, q)
        return x, h, g

    times, calls = [], [0]

    def policy(requests):
        f = lambda k: jnp.asarray(np.stack([r[k] for r in requests]), jnp.float32)
        t0 = time.perf_counter()
        x, h, g = jax.device_get(run(pose_model, timing_model, f("obs"), f("q0_pos"), f("q0_rot"), f("v0"),
                                     jax.random.fold_in(key, calls[0])))
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        # executor_window uses NumPy, so it runs on the host after the jitted call.
        return [ts.executor_window(x, h, g, i) for i in range(len(requests))]

    return policy, times


def evaluate(pose_model, timing_model, stats, rest_start, args, env_args):
    """Run all test and training-start episodes for one checkpoint pair.

    Args:
        pose_model (nnx.Module): PoseRFM with loaded EMA weights.
        timing_model (nnx.Module): TimingGripperNet with loaded EMA weights.
        stats (ts.Stats): Scales.
        rest_start (bool): Executor timing of rest-start fits.
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).

    Returns:
        dict: Scalar results of the checkpoint pair.
    """
    policy, times = make_policy(pose_model, timing_model, stats, args.nfe, args.q, jax.random.PRNGKey(args.seed))
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    jobs += [{"demo": f"demo_{i}", "kind": "train"} for i in range(args.n_train)]
    t0 = time.time()
    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, m=args.m, rest_start=rest_start)
    gaps = [tracking_gap(r) for r in results]
    test = [r["success"] for j, r in zip(jobs, results) if j["kind"] == "test"]
    train = [r["success"] for j, r in zip(jobs, results) if j["kind"] == "train"]
    # The first call of a process includes compilation.
    call_ms = 1e3 * np.array(times[1:] if len(times) > 1 else times)
    return {
        "rollout/success_test": float(np.mean(test)) if test else float("nan"),
        "rollout/success_train": float(np.mean(train)) if train else float("nan"),
        "rollout/inference_ms_median": float(np.median(call_ms)),
        "rollout/inference_ms_max": float(call_ms.max()),
        "rollout/gap_pos_mm_mean": float(np.mean([g[0].mean() for g in gaps])),
        "rollout/gap_pos_mm_max": float(max(g[0].max() for g in gaps)),
        "rollout/gap_rot_deg_mean": float(np.mean([g[1].mean() for g in gaps])),
        "rollout/gap_rot_deg_max": float(max(g[1].max() for g in gaps)),
        "rollout/steps_mean": float(np.mean([r["steps"] for r in results])),
        "rollout/calls_mean": float(np.mean([r["calls"] for r in results])),
        "rollout/wall_s": time.time() - t0,
        "episodes": [{"start": j["demo"], "kind": j["kind"], "success": r["success"], "first": r["first_success_step"],
                      "steps": r["steps"], "gap_pos_mm_max": float(g[0].max()), "gap_rot_deg_max": float(g[1].max())}
                     for j, r, g in zip(jobs, results, gaps)],
    }


def checkpoint(run_dir, step):
    """Return the EMA checkpoint of a step, or the latest one when step is None.

    Args:
        run_dir (Path): Run directory.
        step (int): Checkpoint step, or None.

    Returns:
        tuple: Step (int) and checkpoint path (Path).
    """
    saved = {int(re.findall(r"\d+", p.name)[0]): p for p in run_dir.glob("ema_*.pkl")}
    step = max(saved) if step is None else step
    if step not in saved:
        raise SystemExit(f"{run_dir} has no checkpoint at step {step}")
    return step, saved[step]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-run", type=Path, required=True, help="Stage 1 run directory")
    ap.add_argument("--timing-run", type=Path, required=True, help="Stage 2 run directory")
    ap.add_argument("--pose-step", type=int, help="Stage 1 checkpoint step (default: the latest)")
    ap.add_argument("--timing-step", type=int, help="Stage 2 checkpoint step (default: the latest)")
    ap.add_argument("--q", type=float, default=0.5, help="duration quantile; lower is faster")
    ap.add_argument("--nfe", type=int, default=10, help="Stage 1 sampler steps")
    ap.add_argument("--n-test", type=int, default=50, help="test env seeds from --test-seed")
    ap.add_argument("--test-seed", type=int, default=100000)
    ap.add_argument("--n-train", type=int, default=6, help="training starts demo_0 ... demo_<n-1>")
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m", type=int, default=1, help="segments executed per policy call")
    ap.add_argument("--source", type=Path, default=ROOT / "low_dim_v15.hdf5", help="demos with the MuJoCo models")
    ap.add_argument("--demos-file", type=Path, default=ROOT / "low_dim_abs_q0start.hdf5", help="env_args source")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="disabled")
    args = ap.parse_args()
    if args.wandb != "disabled" and (args.q != 0.5 or args.nfe != 10 or args.m != 1):
        # The W&B keys have no q, nfe or m, so other values would overwrite the default curves.
        ap.error("--q other than 0.5, --nfe other than 10 or --m other than 1 needs --wandb disabled")

    cfgs = {s: json.loads((d / "config.json").read_text()) for s, d in (("pose", args.pose_run),
                                                                         ("timing", args.timing_run))}
    for s, cfg in cfgs.items():
        if cfg["stage"] != s:
            raise SystemExit(f"--{s}-run is a {cfg['stage']} run")
        if "rest_start" not in cfg:
            raise SystemExit(f"--{s}-run config.json has no rest_start; it predates the key")
    if cfgs["pose"]["rest_start"] != cfgs["timing"]["rest_start"]:
        raise SystemExit("the two runs differ in rest_start")
    # Stage 2 reads Stage 1 poses in the scales of its own training, so both runs must share them.
    if (args.pose_run / "stats.json").read_text() != (args.timing_run / "stats.json").read_text():
        raise SystemExit("the two runs have different stats.json")
    stats, _ = wl.load_stats(args.pose_run / "stats.json", cls=ts.Stats)
    rest_start = cfgs["pose"]["rest_start"]

    pose_step, pose_path = checkpoint(args.pose_run, args.pose_step)
    timing_step, timing_path = checkpoint(args.timing_run, args.timing_step)
    pose_model = PoseRFM(nnx.Rngs(params=0, dropout=0), dropout=cfgs["pose"]["dropout"])
    timing_model = TimingGripperNet(nnx.Rngs(params=0, dropout=0), dropout=cfgs["timing"]["dropout"])
    load_params(pose_model, pose_path)
    load_params(timing_model, timing_path)
    pose_model.eval()
    timing_model.eval()

    out_file = args.pose_run / "eval_two_stage.jsonl"
    tag = {"pose_step": pose_step, "timing_run": str(args.timing_run), "timing_step": timing_step, "q": args.q,
           "nfe": args.nfe, "m": args.m}
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if {k: json.loads(line)[k] for k in tag} == tag:
                print(f"already in {out_file}: {tag}")
                return
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]

    r = evaluate(pose_model, timing_model, stats, rest_start, args, env_args)
    r.update(tag | {"rest_start": rest_start})
    with open(out_file, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"pose {pose_step} timing {timing_step} q {args.q} nfe {args.nfe}: success test {r['rollout/success_test']:.2f} "
          f"train {r['rollout/success_train']:.2f} inference {r['rollout/inference_ms_median']:.1f} ms "
          f"gap {r['rollout/gap_pos_mm_mean']:.2f} mm {r['rollout/gap_rot_deg_mean']:.2f} deg "
          f"({r['rollout/wall_s']:.0f} s)", flush=True)
    wb = init_wandb(cfgs["pose"], args.pose_run, args.wandb)
    if wb is not None:
        wb.log({"rollout/train_step": pose_step, **{k: v for k, v in r.items() if k.startswith("rollout/")}})
        wb.finish()


if __name__ == "__main__":
    main()
