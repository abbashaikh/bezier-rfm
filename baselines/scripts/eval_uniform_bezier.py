"""Evaluate relative-pose uniform 0.15 s Bézier RFM-T EMA checkpoints with closed-loop Tool Hang rollouts, with cross-chunk
continuity and jerk diagnostics in the world frame (docs/tool_hang/uniform_bezier_rfm_plan.md).

Run from the repo root, next to baselines/scripts/train_uniform_bezier.py (same --run):
    uv run python baselines/scripts/eval_uniform_bezier.py --run checkpoints/uniform-bezier_rel --watch            # each new checkpoint
    uv run python baselines/scripts/eval_uniform_bezier.py --run checkpoints/uniform-bezier_rel --steps 1900000    # one checkpoint
    uv run python baselines/scripts/eval_uniform_bezier.py --run checkpoints/uniform-bezier_rel --nfe 20 --wandb disabled   # to eval_nfe20.jsonl
    uv run python baselines/scripts/eval_uniform_bezier.py --run checkpoints/uniform-bezier_rel --max-steps 1000 --wandb disabled   # to eval_steps1000.jsonl
    uv run python baselines/scripts/eval_uniform_bezier.py --run checkpoints/uniform-bezier_rel --summary          # Best and Last-10
    uv run python baselines/scripts/eval_uniform_bezier.py --oracle 0     # replay the demo_0 g0 relative tokens (dataset and live ref)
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
from scipy.spatial.transform import Rotation

from baselines.chunk_rfm import flow as chunk
from baselines.uniform_bezier import loader as ub
from bezier_rfm.datasets.split import load_stats
from bezier_rfm.eval.metrics import init_wandb_eval, jerk, summary, tracking_gap
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.fitting import gripper
from bezier_rfm.flow_matching.chunk import ref_pose_from_obs, to_world_poses, world_poses_to_actions
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
T_A = 9  # executed steps per chunk: 3 segments of 0.15 s at 20 Hz
DT = 0.05

_decode = jax.jit(ub.decode_steps)


class UniformBezierExecutor:
    """Execute the T_A decoded steps of each chunk: decoded step i (t + 0.05 (i + 1)) is sent at step k + i."""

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
        """Return the observation indices [k - 1, k] (clipped at 0), as the training windows.

        Returns:
            tuple: Frame indices (2,) and obs_dt (0.0).
        """
        return np.array([max(self.k - 1, 0), self.k]), 0.0

    def step(self, window, last=False):
        """Take all decoded steps of a chunk and move k by T_A.

        Args:
            window (dict): actions, shape (T_A, 7).
            last (bool): Unused (rollout interface).

        Returns:
            tuple: Command indices (T_A,) and absolute actions (T_A, 7).
        """
        idx = np.arange(self.k, self.k + T_A)
        self.k += T_A
        return idx, np.asarray(window["actions"], float)


def to_world(pos, rot, ref_pos, ref_rot, stats):
    """Map normalized relative poses (tokens or decoded steps) to the world frame.

    Args:
        pos (np.ndarray): Normalized relative positions, shape (n, T, 3).
        rot (np.ndarray): Relative rotations, shape (n, T, 3, 3).
        ref_pos (np.ndarray): Reference positions, shape (n, 3).
        ref_rot (np.ndarray): Reference rotations, shape (n, 3, 3).
        stats (chunk.ChunkStats): Scales.

    Returns:
        tuple: World positions (n, T, 3) in m and rotations (n, T, 3, 3), float64.
    """
    return to_world_poses(ub.unnormalize_pos(pos, stats), np.asarray(rot, np.float64), ref_pos, ref_rot)


def window_actions(pos, rot, grip, ref_pos, ref_rot, stats):
    """Decode normalized relative token windows to the T_A absolute OSC_POSE actions of each window.

    Args:
        pos (np.ndarray): Normalized relative token positions, shape (n, T_P, 3).
        rot (np.ndarray): Relative token rotations, shape (n, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (n, T_P).
        ref_pos (np.ndarray): Reference positions, shape (n, 3).
        ref_rot (np.ndarray): Reference rotations, shape (n, 3, 3).
        stats (chunk.ChunkStats): Scales.

    Returns:
        tuple: Actions (n, T_A, 7), and world tokens: positions (n, T_P, 3) in m and rotations (n, T_P, 3, 3).
    """
    # Decoding before the frame map is exact: the per-axis scale commutes with de Casteljau and the geodesic Bézier is
    # equivariant under R -> R R_ref. Small relative values keep float32 precise.
    p, r = jax.device_get(_decode(jnp.asarray(pos, jnp.float32), jnp.asarray(rot, jnp.float32)))
    p, r = to_world(p, r, ref_pos, ref_rot, stats)
    tok_p, tok_r = to_world(pos, rot, ref_pos, ref_rot, stats)
    return world_poses_to_actions(p, r, ub.decode_grip(grip)), tok_p, tok_r


def make_policy(model, stats, nfe, key, log):
    """Build the rollout policy: one sampled chunk per request, plus a log of inference times.

    Args:
        model (nnx.Module): EMA model in eval mode.
        stats (chunk.ChunkStats): Scales from stats.json.
        nfe (int): Sampler steps.
        key (jax.Array): PRNG key of the prior draws.
        log (dict): Filled with the executed world tokens (pos in m, rot, grip) keyed by (demo, call).

    Returns:
        tuple: policy(requests) -> list of {"actions": (T_A, 7)}, and the list of call times in s.
    """
    rot_scale = float(stats.rot_scale)

    @jax.jit
    def run(model, obs, key):
        x0 = chunk.sample_prior(key, obs.shape[0], rot_scale, ub.T_P)
        return chunk.sample(model, x0, obs / stats.obs_scale, nfe, rot_scale)

    times, calls = [], [0]

    def policy(requests):
        raw = np.stack([r["obs"] for r in requests])
        obs = jnp.asarray(raw, jnp.float32)
        t0 = time.perf_counter()
        x = jax.device_get(run(model, obs, jax.random.fold_in(key, calls[0])))
        # Tokens are relative to the grip-site pose of the latest unnormalized frame.
        ref_pos, ref_rot = ref_pose_from_obs(raw[:, -1])
        actions, tok_p, tok_r = window_actions(x.pos, x.rot, x.grip, ref_pos, ref_rot, stats)
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        for i, r in enumerate(requests):
            # Padded requests repeat the last one; keep the first, executed, sample.
            log.setdefault((r["demo"], r["call"]), (tok_p[i], tok_r[i], np.asarray(x.grip[i], np.float64)))
        return [{"actions": a} for a in actions]

    return policy, times


def continuity(tokens):
    """Measure the C0 and C1 gaps between consecutive chunks of one episode, at the shared knot.

    Args:
        tokens (list): Per call, (pos (T_P, 3) in m, rot (T_P, 3, 3), grip (T_P,)), in call order.

    Returns:
        np.ndarray: Per boundary [pos mm, rot deg, lin m/s, ang rad/s], shape (calls - 1, 4).
    """
    out = []
    for (p0, r0, _), (p1, r1, _) in zip(tokens[:-1], tokens[1:]):
        # Previous chunk ends at q[3] (token 7) with outgoing handle H1[3] (token 8); the next starts at q[0] (token 1).
        c0_pos = 1e3 * np.linalg.norm(p1[1] - p0[7])
        c0_rot = np.degrees(Rotation.from_matrix(r0[7].T @ r1[1]).magnitude())
        v_prev, v_next = 3.0 * (p0[8] - p0[7]) / ub.H, 3.0 * (p1[2] - p1[1]) / ub.H
        w_prev = 3.0 * Rotation.from_matrix(r0[7].T @ r0[8]).as_rotvec() / ub.H
        w_next = 3.0 * Rotation.from_matrix(r1[1].T @ r1[2]).as_rotvec() / ub.H
        out.append([c0_pos, c0_rot, np.linalg.norm(v_next - v_prev), np.linalg.norm(w_next - w_prev)])
    return np.array(out).reshape(-1, 4)


def diagnostics(jobs, results, log):
    """Summarize tracking gap, cross-chunk continuity and jerk over all episodes.

    Args:
        jobs (list): Episode dicts with demo.
        results (list): Rollout results, in job order.
        log (dict): Executed tokens keyed by (demo, call).

    Returns:
        tuple: Scalar results (dict) and per-episode results (list of dict).
    """
    gaps = [tracking_gap(r) for r in results]
    cont = [continuity([log[(j["demo"], c)] for c in range(r["calls"])]) for j, r in zip(jobs, results)]
    jerks = [jerk(r["actions"]) for r in results]
    c = np.concatenate(cont)
    lin, ang = np.concatenate([j[0] for j in jerks]), np.concatenate([j[1] for j in jerks])
    out = {
        "rollout/gap_pos_mm_mean": float(np.mean([g[0].mean() for g in gaps])),
        "rollout/gap_pos_mm_max": float(max(g[0].max() for g in gaps)),
        "rollout/gap_rot_deg_mean": float(np.mean([g[1].mean() for g in gaps])),
        "rollout/gap_rot_deg_max": float(max(g[1].max() for g in gaps)),
        "rollout/jerk_pos_p95": float(np.percentile(lin, 95)),
        "rollout/jerk_rot_p95": float(np.percentile(ang, 95)),
    }
    for i, name in enumerate(("c0_pos_mm", "c0_rot_deg", "c1_lin", "c1_ang")):
        out[f"rollout/{name}_mean"] = float(c[:, i].mean()) if len(c) else 0.0
        out[f"rollout/{name}_p95"] = float(np.percentile(c[:, i], 95)) if len(c) else 0.0
    eps = [{"gap_pos_mm_max": float(g[0].max()), "gap_rot_deg_max": float(g[1].max()),
            "c0_pos_mm_max": float(k[:, 0].max()) if len(k) else 0.0, "c1_lin_max": float(k[:, 2].max()) if len(k) else 0.0,
            "jerk_pos_p95": float(np.percentile(jk[0], 95)), "jerk_rot_p95": float(np.percentile(jk[1], 95))}
           for g, k, jk in zip(gaps, cont, jerks)]
    return out, eps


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
                      max_steps=args.max_steps, stop_on_success=True, executor_cls=UniformBezierExecutor)
    diag, eps = diagnostics(jobs, results, log)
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


def replay(args, env_args, w, wn, stats, n_steps, live):
    """Replay the g0 relative tokens of one demo, mapped to world frame with the dataset or the live reference pose.

    Args:
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).
        w (dict): Relative windows from ub.make_windows (with ref_pos, ref_rot).
        wn (dict): Normalized windows.
        stats (chunk.ChunkStats): Scales.
        n_steps (int): Replayed steps.
        live (bool): Map with the reference pose of the live observation instead of the dataset one.

    Returns:
        tuple: Rollout result (dict), log of executed world tokens (dict), per call the live-vs-dataset reference gap
            (pos m, rot rad), shape (calls, 2).
    """
    log, drift = {}, []

    def policy(requests):
        # Call c is anchored at step 9 c, a g0 knot (t % 3 == 0); its window is row t of this demo.
        t = np.array([T_A * r["call"] for r in requests])
        live_p, live_r = ref_pose_from_obs(np.stack([r["obs"][-1] for r in requests]))
        ref_p, ref_r = (live_p, live_r) if live else (w["ref_pos"][t], w["ref_rot"][t])
        actions, tok_p, tok_r = window_actions(wn["pos"][t], wn["rot"][t], wn["grip"][t], ref_p, ref_r, stats)
        for i, r in enumerate(requests):
            if (r["demo"], r["call"]) not in log:
                drift.append((np.linalg.norm(live_p[i] - w["ref_pos"][t[i]]),
                              Rotation.from_matrix(live_r[i].T @ w["ref_rot"][t[i]]).magnitude()))
                log[(r["demo"], r["call"])] = (tok_p[i], tok_r[i], wn["grip"][t[i]].astype(np.float64))
        return [{"actions": a} for a in actions]

    res = rollout(env_args, str(args.source), [{"demo": f"demo_{args.oracle}", "kind": "train"}], policy, n_envs=1,
                  batch_size=1, max_steps=n_steps, executor_cls=UniformBezierExecutor)
    return res[0], log, np.array(drift)


def oracle(args, cfg, env_args):
    """Replay the g0 relative tokens of one demo through the evaluator's mapping, decode and executor, and check them.

    Args:
        args (Namespace): Command-line arguments.
        cfg (dict): Config with data and fits_dir.
        env_args (str): Environment metadata (absolute OSC controller).

    Returns:
        bool: True if all checks of the dataset-reference replay pass.
    """
    d = args.oracle
    fits_dir = Path(args.fits_dir or cfg["fits_dir"])
    obs = ub.load_obs(cfg["data"], [d])
    w = ub.make_windows(obs, ub.load_fits(fits_dir, [d]), [d])
    stats = ub.fit_stats(obs, w)
    wn = ub.normalize(w, stats)
    with h5py.File(fits_dir / f"demo_{d}_g0.hdf5", "r") as f:
        fit_actions, n_real = f["actions"][()], int(f.attrs["n_real"])
        fit_g, fit_big_g, h = f["grip_g"][()], f["grip_G"][()], f["h"][()]
    jobs = [{"demo": f"demo_{d}", "kind": "train"}]

    # 1. Dataset reference: the commands must equal the world-frame fit actions.
    res, log, drift = replay(args, env_args, w, wn, stats, n_real, live=False)
    diag, _ = diagnostics(jobs, [res], log)
    a = res["actions"][:n_real]
    e_pos = np.abs(a[:, :3] - fit_actions[:n_real, :3]).max()
    e_rot = (Rotation.from_rotvec(a[:, 3:6]).inv() * Rotation.from_rotvec(fit_actions[:n_real, 3:6])).magnitude().max()
    e_grip = np.abs(a[:, 6] - gripper.decode(fit_g, fit_big_g, h, DT * np.arange(1, n_real + 1))).max()
    c0 = max(diag["rollout/c0_pos_mm_p95"], diag["rollout/c0_rot_deg_p95"])
    c1 = max(diag["rollout/c1_lin_p95"], diag["rollout/c1_ang_p95"])
    ok = max(e_pos, e_rot, e_grip) < args.tol and c0 < 1e3 * args.tol and c1 < args.tol
    print(f"{'PASS' if ok else 'FAIL'} oracle demo_{d} (dataset ref): {n_real} steps, {res['calls']} calls, success "
          f"{res['success']} (first at {res['first_success_step']}); commands vs fit pos {e_pos:.2e} m, rot {e_rot:.2e} rad, "
          f"grip {e_grip:.2e}; C0 p95 {diag['rollout/c0_pos_mm_p95']:.2e} mm {diag['rollout/c0_rot_deg_p95']:.2e} deg; "
          f"C1 p95 {diag['rollout/c1_lin_p95']:.2e} m/s {diag['rollout/c1_ang_p95']:.2e} rad/s; "
          f"jerk p95 {diag['rollout/jerk_pos_p95']:.2f} m/s^3 {diag['rollout/jerk_rot_p95']:.2f} rad/s^3", flush=True)
    print(f"  live vs dataset reference per call: pos p50 {1e3 * np.median(drift[:, 0]):.2f} p95 "
          f"{1e3 * np.percentile(drift[:, 0], 95):.2f} max {1e3 * drift[:, 0].max():.2f} mm, rot p50 "
          f"{np.degrees(np.median(drift[:, 1])):.3f} p95 {np.degrees(np.percentile(drift[:, 1], 95)):.3f} max "
          f"{np.degrees(drift[:, 1].max()):.3f} deg", flush=True)

    # 2. Live reference (deployment mapping): drift and success only.
    res, log, drift = replay(args, env_args, w, wn, stats, n_real, live=True)
    diag, _ = diagnostics(jobs, [res], log)
    print(f"INFO oracle demo_{d} (live ref): {len(res['actions'])} steps, {res['calls']} calls, success {res['success']} "
          f"(first at {res['first_success_step']}); live vs dataset reference pos p50 {1e3 * np.median(drift[:, 0]):.2f} "
          f"p95 {1e3 * np.percentile(drift[:, 0], 95):.2f} max {1e3 * drift[:, 0].max():.2f} mm, rot p95 "
          f"{np.degrees(np.percentile(drift[:, 1], 95)):.3f} max {np.degrees(drift[:, 1].max()):.3f} deg; "
          f"C0 p95 {diag['rollout/c0_pos_mm_p95']:.2f} mm {diag['rollout/c0_rot_deg_p95']:.3f} deg", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="training run directory")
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
    ap.add_argument("--oracle", type=int, help="replay the g0 relative tokens of this demo index and check them (no model)")
    ap.add_argument("--config", default="configs/tool_hang_uniform_bezier.json", help="data paths for --oracle")
    ap.add_argument("--fits-dir", help="grid fit directory for --oracle (overrides the config)")
    ap.add_argument("--tol", type=float, default=1e-6, help="--oracle tolerance")
    args = ap.parse_args()
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]
    if args.oracle is not None:
        sys.exit(0 if oracle(args, json.loads(Path(args.config).read_text()), env_args) else 1)
    if args.run is None:
        ap.error("--run is required without --oracle")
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
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), t_p=cfg["t_p"], dropout=cfg["dropout"])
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
                  f"{r['rollout/c0_rot_deg_p95']:.2f} deg C1 p95 {r['rollout/c1_lin_p95']:.3f} m/s {r['rollout/c1_ang_p95']:.3f} rad/s "
                  f"| jerk p95 {r['rollout/jerk_pos_p95']:.1f} m/s^3 {r['rollout/jerk_rot_p95']:.1f} rad/s^3 "
                  f"({r['rollout/wall_s']:.0f} s)", flush=True)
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
