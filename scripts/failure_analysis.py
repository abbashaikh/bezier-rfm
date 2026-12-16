"""H33: run one checkpoint with Tool Hang phase flags and save every episode for failure analysis.

Run from the repo root:
    uv run python scripts/failure_analysis.py --run checkpoints/h30 --step 1900000
Two-stage policy (H39): --run is the Stage 1 run, --timing-run the Stage 2 run.
    uv run python scripts/failure_analysis.py --run checkpoints/h36_pose_full --step 1900000 \
        --timing-run checkpoints/h36_timing_full --out docs/tool_hang/h39/h36_full_1900000.npz
Joint RFM policy (H41): --joint, --run is the joint run.
    uv run python scripts/failure_analysis.py --joint --run checkpoints/h41_joint --step 1900000 \
        --out docs/tool_hang/h41/h41_joint_1900000.npz
Dense-chunk RFM policy (H50): --chunk, --run is the chunk run.
    uv run python scripts/failure_analysis.py --chunk --run checkpoints/h50 --step 1900000 --n-test 50 \
        --demos-file data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5 --out docs/tool_hang/h50/h50_1900000.npz
Dense-chunk DDPM policy (H51): --ddpm, --run is the DDPM run; --ddim-steps N samples with DDIM.
    uv run python scripts/failure_analysis.py --ddpm --ddim-steps 10 --run checkpoints/dp-t --step 1900000 --n-test 50 \
        --demos-file data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5 --out docs/tool_hang/h53/dpt_ddim10_1900000.npz
Uniform-Bezier RFM policy (H55): --uniform-bezier, --run is the uniform-Bezier run.
    uv run python scripts/failure_analysis.py --uniform-bezier --run checkpoints/uniform-bezier --step 1900000 \
        --demos-file data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5 --out docs/tool_hang/h58/ub_1900000.npz
"""

import argparse
import json
from pathlib import Path

import h5py
import jax
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.diffusion import ddpm
from bezier_rfm.flow_matching import chunk
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.models.transformer import SplineTransformer
from bezier_rfm.models.two_stage import PoseRFM, TimingGripperNet
from bezier_rfm.policy.executor import Executor
from bezier_rfm.policy.joint_executor import JointExecutor
from bezier_rfm.training import load_params
import eval_chunk as ec
import eval_ddpm as ed
import eval_joint as ej
import eval_two_stage as ets
import eval_uniform_bezier as eub
from eval import ROOT, make_policy

PHASES = ("frame grasped", "frame assembled", "tool grasped", "tool hung")


def save_episodes(path, jobs, results, meta):
    """Write all episodes of one run to an npz file.

    Args:
        path (Path): Output file.
        jobs (list): Episode dicts with demo and kind.
        results (list): Rollout results, one per job.
        meta (dict): Run settings, stored as JSON.

    Returns:
        None: Nothing.
    """
    arrays = {"meta": json.dumps(meta), "start": np.array([str(j["demo"]) for j in jobs]),
              "kind": np.array([j["kind"] for j in jobs]), "success": np.array([r["success"] for r in results]),
              "first": np.array([-1 if r["first_success_step"] is None else r["first_success_step"] for r in results])}
    for i, r in enumerate(results):
        for k in ("actions", "achieved_pos", "achieved_rot", "obs", "phases", "call_steps", "chunks"):
            if k not in r:
                continue
            arrays[f"{i}/{k}"] = r[k]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run directory")
    ap.add_argument("--step", type=int, required=True, help="checkpoint step")
    ap.add_argument("--n-test", type=int, default=200, help="test env seeds from --test-seed")
    ap.add_argument("--test-seed", type=int, default=100000)
    ap.add_argument("--n-train", type=int, default=6, help="training starts demo_0 ... demo_<n-1>")
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--m", type=int, default=1, help="segments executed per policy call")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", type=Path, default=ROOT / "low_dim_v15.hdf5", help="demos with the MuJoCo models")
    ap.add_argument("--demos-file", type=Path, default=ROOT / "low_dim_abs_q0start.hdf5", help="env_args source")
    ap.add_argument("--out", type=Path, help="output npz (default: docs/tool_hang/h33/<run>_<step>.npz)")
    ap.add_argument("--timing-run", help="Stage 2 run directory; makes --run the Stage 1 run of a two-stage policy")
    ap.add_argument("--timing-step", type=int, help="Stage 2 checkpoint step (default: --step)")
    ap.add_argument("--nfe", type=int, default=10, help="sampler steps (two-stage Stage 1 and joint)")
    ap.add_argument("--q", type=float, default=0.5, help="duration quantile (two-stage only)")
    ap.add_argument("--joint", action="store_true", help="--run is a joint RFM run (plan.md 12)")
    ap.add_argument("--chunk", action="store_true", help="--run is a dense-chunk RFM run (H50)")
    ap.add_argument("--ddpm", action="store_true", help="--run is a dense-chunk DDPM run (H51)")
    ap.add_argument("--uniform-bezier", action="store_true", help="--run is a uniform-Bezier RFM run (H55)")
    ap.add_argument("--ddim-steps", type=int, help="DDIM steps (--ddpm only; default: DDPM over all K steps)")
    args = ap.parse_args()
    run_dir = Path(args.run)
    cfg = json.loads((run_dir / "config.json").read_text())
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]
    rest_start = False
    executor_cls = Executor
    if args.joint:
        _, stats, model, _ = ej.load_policy_model(run_dir, args.step)
        rest_start = cfg["rest_start"]
        executor_cls = JointExecutor
        policy, _ = ej.make_policy(model, stats, args.nfe, jax.random.PRNGKey(args.seed))
    elif args.chunk:
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
        load_params(model, run_dir / f"ema_{args.step:07d}.pkl")
        model.eval()
        executor_cls = ec.ChunkExecutor
        policy, _ = ec.make_policy(model, stats, args.nfe, jax.random.PRNGKey(args.seed))
    elif args.ddpm:
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_out=10, dropout=cfg["dropout"], time_emb="dp")
        load_params(model, run_dir / f"ema_{args.step:07d}.pkl")
        model.eval()
        executor_cls = ec.ChunkExecutor
        sched = ddpm.make_schedule(cfg["num_train_timesteps"])
        policy, _ = ed.make_policy(model, stats, sched, args.ddim_steps, jax.random.PRNGKey(args.seed))
    elif args.uniform_bezier:
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), t_p=cfg["t_p"], dropout=cfg["dropout"])
        load_params(model, run_dir / f"ema_{args.step:07d}.pkl")
        model.eval()
        executor_cls = eub.UniformBezierExecutor
        policy, _ = eub.make_policy(model, stats, args.nfe, jax.random.PRNGKey(args.seed), {})
    elif args.timing_run is None:
        stats, _ = wl.load_stats(run_dir / "stats.json")
        model = SplineTransformer(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
        load_params(model, run_dir / f"ema_{args.step:07d}.pkl")
        model.eval()
        policy, _ = make_policy(model, stats, cfg["nfe"], jax.random.PRNGKey(args.seed))
    else:
        timing_dir = Path(args.timing_run)
        timing_cfg = json.loads((timing_dir / "config.json").read_text())
        if cfg["rest_start"] != timing_cfg["rest_start"]:
            raise SystemExit("the two runs differ in rest_start")
        # Stage 2 reads Stage 1 poses in the scales of its own training, so both runs must share them.
        if (run_dir / "stats.json").read_text() != (timing_dir / "stats.json").read_text():
            raise SystemExit("the two runs have different stats.json")
        rest_start = cfg["rest_start"]
        stats, _ = wl.load_stats(run_dir / "stats.json", cls=ts.Stats)
        pose_model = PoseRFM(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
        timing_model = TimingGripperNet(nnx.Rngs(params=0, dropout=0), dropout=timing_cfg["dropout"])
        load_params(pose_model, ets.checkpoint(run_dir, args.step)[1])
        load_params(timing_model, ets.checkpoint(timing_dir, args.timing_step or args.step)[1])
        pose_model.eval()
        timing_model.eval()
        policy, _ = ets.make_policy(pose_model, timing_model, stats, args.nfe, args.q, jax.random.PRNGKey(args.seed))
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    jobs += [{"demo": f"demo_{i}", "kind": "train"} for i in range(args.n_train)]
    chunks = {}
    if args.chunk or args.ddpm or args.uniform_bezier:
        inner = policy

        def policy(requests):
            # Keep every full predicted chunk; padding repeats the last request, so the first entry per key is the real one.
            out = inner(requests)
            for r, w in zip(requests, out):
                chunks.setdefault((str(r["demo"]), r["call"]), w["actions"])
            return out

    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, m=args.m, rest_start=rest_start,
                      executor_cls=executor_cls)
    if chunks:
        for j, r in zip(jobs, results):
            r["chunks"] = np.stack([chunks[(str(j["demo"]), c)] for c in range(r["calls"])])
    out = args.out or Path("docs/tool_hang/h33") / f"{run_dir.name}_{args.step}.npz"
    save_episodes(out, jobs, results, {**vars(args), "source": str(args.source), "demos_file": str(args.demos_file),
                                       "out": str(out), "phases": PHASES, "rest_start": rest_start})
    for kind in ("test", "train"):
        ph = [r["phases"].any(axis=0) for j, r in zip(jobs, results) if j["kind"] == kind]
        if ph:
            print(kind, ", ".join(f"{n} {np.mean([p[i] for p in ph]):.2f}" for i, n in enumerate(PHASES)))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
