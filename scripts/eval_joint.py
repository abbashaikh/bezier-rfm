"""Evaluate a joint RFM EMA checkpoint (plan.md 12) with closed-loop Tool Hang rollouts.

Run from the repo root:
    uv run python scripts/eval_joint.py --run checkpoints/h41_joint
    uv run python scripts/eval_joint.py --run checkpoints/h41_joint --step 190000 --n-test 200 --wandb disabled
Results are appended to <run>/eval_joint.jsonl. The W&B key comes only from the WANDB_API_KEY environment variable.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.flow_matching import h45
from bezier_rfm.flow_matching import joint as jt
from bezier_rfm.policy.joint_executor import JointExecutor
from bezier_rfm.training import load_params
from eval import ROOT, init_wandb, tracking_gap
from eval_two_stage import checkpoint
from train_joint import build


def make_policy(model, stats, nfe, key):
    """Build the rollout policy: one joint sample per request, plus a log of inference times.

    Args:
        model (nnx.Module): JointRFM or SegmentRFM in eval mode.
        stats (jt.Stats or h45.Stats): Scales from stats.json; their type picks the flow module.
        nfe (int): Sampler steps.
        key (jax.Array): PRNG key of the prior draws.

    Returns:
        tuple: policy(requests) -> list of window dicts, and the list of call times in s.
    """
    mod = h45 if isinstance(stats, h45.Stats) else jt

    @jax.jit
    def run(model, obs, q0_pos, q0_rot, v0, g0, gv0, key):
        cond = mod.make_cond_from(obs, q0_pos, q0_rot, v0, g0, gv0, stats)
        x = mod.sample(model, mod.sample_prior(key, cond, stats), cond, stats, nfe)
        # Decode on the device; executor_window then reads the joint layout on the host.
        return mod.to_joint(x), mod.durations(x, stats)

    times, calls = [], [0]

    def policy(requests):
        f = lambda k: jnp.asarray(np.stack([r[k] for r in requests]), jnp.float32)
        t0 = time.perf_counter()
        x, h = jax.device_get(run(model, f("obs"), f("q0_pos"), f("q0_rot"), f("v0"), f("g0"), f("gv0"),
                                  jax.random.fold_in(key, calls[0])))
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        # executor_window uses NumPy, so it runs on the host after the jitted call.
        return [jt.executor_window(x, h, i) for i in range(len(requests))]

    return policy, times


def load_policy_model(run_dir, step):
    """Load the config, scales and EMA model of a joint run.

    Args:
        run_dir (Path): Run directory.
        step (int): Checkpoint step, or None for the latest.

    Returns:
        tuple: Config (dict), stats (jt.Stats or h45.Stats), model (JointRFM or SegmentRFM in eval mode) and the step (int).
    """
    cfg = json.loads((run_dir / "config.json").read_text())
    mod, model = build(cfg, nnx.Rngs(params=0, dropout=0))
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=mod.Stats)
    step, path = checkpoint(run_dir, step)
    load_params(model, path)
    model.eval()
    return cfg, stats, model, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="joint run directory")
    ap.add_argument("--step", type=int, help="checkpoint step (default: the latest)")
    ap.add_argument("--nfe", type=int, default=10, help="sampler steps")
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
    if args.wandb != "disabled" and (args.nfe != 10 or args.m != 1 or args.n_test != 50):
        # The W&B keys have no nfe, m or n_test, so other values would overwrite the default curves.
        ap.error("--nfe other than 10, --m other than 1 or --n-test other than 50 needs --wandb disabled")

    cfg, stats, model, step = load_policy_model(args.run, args.step)
    out_file = args.run / "eval_joint.jsonl"
    tag = {"step": step, "nfe": args.nfe, "m": args.m, "n_test": args.n_test, "seed": args.seed}
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if {k: json.loads(line).get(k) for k in tag} == tag:
                print(f"already in {out_file}: {tag}")
                return
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]

    policy, times = make_policy(model, stats, args.nfe, jax.random.PRNGKey(args.seed))
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    jobs += [{"demo": f"demo_{i}", "kind": "train"} for i in range(args.n_train)]
    t0 = time.time()
    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, m=args.m, rest_start=cfg["rest_start"],
                      executor_cls=JointExecutor)
    gaps = [tracking_gap(r) for r in results]
    test = [r["success"] for j, r in zip(jobs, results) if j["kind"] == "test"]
    train = [r["success"] for j, r in zip(jobs, results) if j["kind"] == "train"]
    # The first call of a process includes compilation.
    call_ms = 1e3 * np.array(times[1:] if len(times) > 1 else times)
    r = {"rollout/success_test": float(np.mean(test)) if test else float("nan"),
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
                      for j, r, g in zip(jobs, results, gaps)]} | tag | {"rest_start": cfg["rest_start"]}
    with open(out_file, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"step {step} nfe {args.nfe}: success test {r['rollout/success_test']:.2f} train {r['rollout/success_train']:.2f} "
          f"inference {r['rollout/inference_ms_median']:.1f} ms gap {r['rollout/gap_pos_mm_mean']:.2f} mm "
          f"({r['rollout/wall_s']:.0f} s)", flush=True)
    wb = init_wandb(cfg, args.run, args.wandb)
    if wb is not None:
        wb.log({"rollout/train_step": step, **{k: v for k, v in r.items() if k.startswith("rollout/")}})
        wb.finish()


if __name__ == "__main__":
    main()
