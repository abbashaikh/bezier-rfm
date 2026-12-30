"""Evaluate relative-pose dense-chunk RFM-T EMA checkpoints with closed-loop Tool Hang rollouts, with cross-chunk c0 and
jerk diagnostics (docs/tool_hang/chunk_rfm_plan.md §7.2).

Run from the repo root, next to baselines/scripts/train_chunk.py (same --run):
    uv run python baselines/scripts/eval_chunk.py --run checkpoints/chunk-rfm_rel --watch            # each new checkpoint until the last
    uv run python baselines/scripts/eval_chunk.py --run checkpoints/chunk-rfm_rel --steps 1900000    # one checkpoint
    uv run python baselines/scripts/eval_chunk.py --run checkpoints/chunk-rfm_rel --nfe 20 --wandb disabled   # NFE sweep, to eval_nfe20.jsonl
    uv run python baselines/scripts/eval_chunk.py --run checkpoints/chunk-rfm_rel --max-steps 1000 --wandb disabled   # to eval_steps1000.jsonl
    uv run python baselines/scripts/eval_chunk.py --run checkpoints/chunk-rfm_rel --summary          # Best and Last-10 of the saved results
The W&B key comes only from the WANDB_API_KEY environment variable.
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

from bezier_rfm.datasets.split import load_stats
from baselines.chunk_rfm import flow as chunk
from bezier_rfm.eval.metrics import chunk_diagnostics, init_wandb_eval, summary
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.flow_matching.chunk import ref_pose_from_obs, to_world_poses, world_poses_to_actions
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
# DP-T: execute chunk steps 1 .. T_A (step 0 is the action of the previous observation step).
T_A = 8


class ChunkExecutor:
    """Execute T_A actions of each chunk, as DP-T: chunk step i + 1 is sent at step k + i."""

    def __init__(self, q0_pos, q0_rot, v0=None, m=1, rest_start=False):
        """Start an episode; the start pose and velocity are kept for the rollout interface only.

        Args:
            q0_pos (np.ndarray): Start position, shape (3,).
            q0_rot (np.ndarray): Start rotation, shape (3, 3).
            v0 (np.ndarray): Start velocity, shape (6,); None means rest.
            m (int): Unused (rollout interface).
            rest_start (bool): Unused (rollout interface).
        """
        self.q_pos, self.q_rot = np.asarray(q0_pos, float), np.asarray(q0_rot, float)
        self.v = np.zeros(6) if v0 is None else np.asarray(v0, float)
        self.k = 0

    def obs_frames(self):
        """Return the observation indices [k - 1, k] (clipped at 0), as the training chunks.

        Returns:
            tuple: Frame indices (2,) and obs_dt (0.0).
        """
        return np.array([max(self.k - 1, 0), self.k]), 0.0

    def step(self, window, last=False):
        """Take the executed slice of a chunk and move k by T_A.

        Args:
            window (dict): actions, shape (T_P, 7).
            last (bool): Unused (rollout interface).

        Returns:
            tuple: Command indices (T_A,) and absolute actions (T_A, 7).
        """
        idx = np.arange(self.k, self.k + T_A)
        self.k += T_A
        return idx, np.asarray(window["actions"][1:1 + T_A], float)


def make_policy(model, stats, nfe, key, log):
    """Build the rollout policy: one sampled chunk per request, plus a log of inference times.

    Args:
        model (nnx.Module): EMA model in eval mode.
        stats (chunk.ChunkStats): Scales from stats.json.
        nfe (int): Sampler steps.
        key (jax.Array): PRNG key of the prior draws.
        log (dict): Filled with the absolute actions (T_P, 7) of each chunk keyed by (demo, call).

    Returns:
        tuple: policy(requests) -> list of {"actions": (T_P, 7)}, and the list of call times in s.
    """
    rot_scale = float(stats.rot_scale)

    @jax.jit
    def run(model, obs, key):
        x0 = chunk.sample_prior(key, obs.shape[0], rot_scale)
        return chunk.sample(model, x0, obs / stats.obs_scale, nfe, rot_scale)

    times, calls = [], [0]

    def policy(requests):
        raw = np.stack([r["obs"] for r in requests])
        obs = jnp.asarray(raw, jnp.float32)
        t0 = time.perf_counter()
        x = jax.device_get(run(model, obs, jax.random.fold_in(key, calls[0])))
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        # Tokens are relative to the grip-site pose of the latest unnormalized frame.
        ref_pos, ref_rot = ref_pose_from_obs(raw[:, -1])
        pos, rot = to_world_poses(np.asarray(x.pos, np.float64) * np.asarray(stats.pos_scale, np.float64),
                                     np.asarray(x.rot, np.float64), ref_pos, ref_rot)
        actions = world_poses_to_actions(pos, rot, x.grip)
        for r, a in zip(requests, actions):
            # Padded requests repeat the last one; keep the first, executed, sample.
            log.setdefault((r["demo"], r["call"]), a)
        return [{"actions": a} for a in actions]

    return policy, times


def evaluate(path, model, stats, args, env_args, nfe):
    """Run all test and training-start episodes for one checkpoint.

    Args:
        path (Path): EMA checkpoint.
        model (nnx.Module): Model with the run's structure.
        stats (chunk.ChunkStats): Scales.
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).
        nfe (int): Sampler steps.

    Returns:
        dict: Scalar results of the checkpoint.
    """
    load_params(model, path)
    model.eval()
    log = {}
    policy, times = make_policy(model, stats, nfe, jax.random.PRNGKey(args.seed), log)
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    jobs += [{"demo": f"demo_{i}", "kind": "train"} for i in range(args.n_train)]
    t0 = time.time()
    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, executor_cls=ChunkExecutor)
    diag, eps = chunk_diagnostics(jobs, results, log)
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
    ap.add_argument("--nfe", type=int, help="sampler steps (default: the run config)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", type=Path, default=ROOT / "low_dim_v15.hdf5", help="demos with the MuJoCo models")
    ap.add_argument("--demos-file", type=Path, default=ROOT / "low_dim_abs.hdf5", help="env_args source")
    ap.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    args = ap.parse_args()
    run_dir = Path(args.run)
    cfg = json.loads((run_dir / "config.json").read_text())
    nfe = args.nfe or cfg["nfe"]
    name = "eval" if nfe == cfg["nfe"] else f"eval_nfe{nfe}"
    out_file = run_dir / (name + ("" if args.max_steps == 700 else f"_steps{args.max_steps}") + ".jsonl")
    if args.summary:
        summary(out_file)
        return
    if nfe != cfg["nfe"] and args.wandb != "disabled":
        # The W&B keys have no NFE, so another NFE would overwrite the curves of the training run.
        ap.error("--nfe other than the config's needs --wandb disabled")
    if args.max_steps != 700 and args.wandb != "disabled":
        ap.error("--max-steps other than 700 needs --wandb disabled")
    stats, _ = load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
    done = set()
    if out_file.exists():
        done = {json.loads(line)["step"] for line in out_file.read_text().splitlines()}
    wb = init_wandb_eval(cfg, run_dir, args.wandb)
    last = cfg["steps"]

    while True:
        saved = {int(re.findall(r"\d+", p.name)[0]): p for p in run_dir.glob("ema_*.pkl")}
        todo = sorted(s for s in saved if s not in done and (not args.steps or s in args.steps))
        for step in todo:
            r = evaluate(saved[step], model, stats, args, env_args, nfe)
            r["step"] = step
            r["nfe"] = nfe
            r["max_steps"] = args.max_steps
            with open(out_file, "a") as f:
                f.write(json.dumps(r) + "\n")
            done.add(step)
            print(f"step {step} nfe {nfe}: success test {r['rollout/success_test']:.2f} train {r['rollout/success_train']:.2f} "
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
