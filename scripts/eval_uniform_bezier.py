"""H52: evaluate uniform 0.15 s Bézier RFM-T EMA checkpoints with closed-loop Tool Hang rollouts, with cross-chunk
continuity and jerk diagnostics (docs/tool_hang/uniform_bezier_rfm_impl.md §2.6).

Run from the repo root, next to scripts/train_uniform_bezier.py (same --run):
    uv run python scripts/eval_uniform_bezier.py --run checkpoints/h52 --watch            # each new checkpoint until the last
    uv run python scripts/eval_uniform_bezier.py --run checkpoints/h52 --steps 1900000    # one checkpoint
    uv run python scripts/eval_uniform_bezier.py --run checkpoints/h52 --nfe 20 --wandb disabled   # NFE sweep, to eval_nfe20.jsonl
    uv run python scripts/eval_uniform_bezier.py --run checkpoints/h52 --max-steps 1000 --wandb disabled   # to eval_steps1000.jsonl
    uv run python scripts/eval_uniform_bezier.py --run checkpoints/h52 --summary          # Best and Last-10 of the saved results
    uv run python scripts/eval_uniform_bezier.py --oracle 0                               # replay the demo_0 g0 fit tokens (Stage 3 check)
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

from bezier_rfm.datasets import uniform_bezier_loader as ub
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.fitting import gripper
from bezier_rfm.flow_matching import chunk
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
T_A = 9  # executed steps per chunk: 3 segments of 0.15 s at 20 Hz
DT = 0.05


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


def to_metres(pos, stats):
    """Map normalized token positions back to metres.

    Args:
        pos (np.ndarray): Normalized positions, shape (..., 3).
        stats (chunk.ChunkStats): Scales.

    Returns:
        np.ndarray: Positions in m, shape (..., 3).
    """
    lo, hi = np.asarray(stats.pos_min, np.float64), np.asarray(stats.pos_max, np.float64)
    return (np.asarray(pos, np.float64) + 1.0) / 2.0 * (hi - lo) + lo


def chunk_actions(pos, rot, grip, stats):
    """Decode token windows to the T_A absolute OSC_POSE actions of each window.

    Args:
        pos (np.ndarray): Normalized decoded positions, shape (n, T_A, 3).
        rot (np.ndarray): Decoded rotations, shape (n, T_A, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (n, T_P).
        stats (chunk.ChunkStats): Scales.

    Returns:
        np.ndarray: Actions, shape (n, T_A, 7).
    """
    # Positions are decoded in normalized space: the per-axis affine scale commutes with de Casteljau.
    return chunk.to_actions(chunk.ChunkState(pos, rot, ub.decode_grip(grip)), stats)


def make_policy(model, stats, nfe, key, log):
    """Build the rollout policy: one sampled chunk per request, plus a log of inference times.

    Args:
        model (nnx.Module): EMA model in eval mode.
        stats (chunk.ChunkStats): Scales from stats.json.
        nfe (int): Sampler steps.
        key (jax.Array): PRNG key of the prior draws.
        log (dict): Filled with the executed tokens (pos in m, rot, grip) keyed by (demo, call).

    Returns:
        tuple: policy(requests) -> list of {"actions": (T_A, 7)}, and the list of call times in s.
    """
    @jax.jit
    def run(model, obs, key):
        x = chunk.sample(model, chunk.sample_prior(key, obs.shape[0], ub.T_P), obs / stats.obs_scale, nfe)
        return x, ub.decode_steps(x.pos, x.rot)

    times, calls = [], [0]

    def policy(requests):
        obs = jnp.asarray(np.stack([r["obs"] for r in requests]), jnp.float32)
        t0 = time.perf_counter()
        x, (pos, rot) = jax.device_get(run(model, obs, jax.random.fold_in(key, calls[0])))
        actions = chunk_actions(pos, rot, x.grip, stats)
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        for i, r in enumerate(requests):
            # Padded requests repeat the last one; keep the first, executed, sample.
            log.setdefault((r["demo"], r["call"]), (to_metres(x.pos[i], stats), np.asarray(x.rot[i], np.float64),
                                                    np.asarray(x.grip[i], np.float64)))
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


def jerk(actions):
    """Compute the translational and rotational jerk of the executed 20 Hz commands.

    Args:
        actions (np.ndarray): Executed actions, shape (S, 7).

    Returns:
        tuple: Translational jerk in m/s^3, shape (S - 3,), and rotational jerk in rad/s^3, shape (S - 3,).
    """
    lin = np.linalg.norm(np.diff(actions[:, :3], 3, axis=0), axis=1) / DT**3
    r = Rotation.from_rotvec(actions[:, 3:6])
    w = (r[:-1].inv() * r[1:]).as_rotvec() / DT  # body angular velocity between steps
    ang = np.linalg.norm(np.diff(w, 2, axis=0), axis=1) / DT**2
    return lin, ang


def tracking_gap(res):
    """Compute the gap between commanded and achieved grip-site poses after each step of one episode.

    Args:
        res (dict): Rollout result with actions (S, 7), achieved_pos (S, 3), achieved_rot (S, 3, 3).

    Returns:
        tuple: Position gap in mm and rotation gap in deg, each shape (S,).
    """
    a = res["actions"]
    n = len(a)
    pos = np.linalg.norm(a[:, :3] - res["achieved_pos"][:n], axis=1) * 1e3
    rel = Rotation.from_rotvec(a[:, 3:6]).inv() * Rotation.from_matrix(res["achieved_rot"][:n])
    return pos, np.degrees(rel.magnitude())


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


def oracle(args, cfg, env_args):
    """Replay the g0 fit tokens of one demo through the evaluator's decode and executor, and check the commands.

    Args:
        args (Namespace): Command-line arguments.
        cfg (dict): Config with data and fits_dir.
        env_args (str): Environment metadata (absolute OSC controller).

    Returns:
        bool: True if all checks pass.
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
    log = {}

    def policy(requests):
        # Call c is anchored at step 9 c, a g0 knot (t % 3 == 0); its window is row t of this demo.
        t = np.array([T_A * r["call"] for r in requests])
        pos, rot = jax.device_get(ub.decode_steps(jnp.asarray(wn["pos"][t]), jnp.asarray(wn["rot"][t])))
        for r, ti in zip(requests, t):
            log.setdefault((r["demo"], r["call"]), (to_metres(wn["pos"][ti], stats), wn["rot"][ti].astype(np.float64),
                                                    wn["grip"][ti].astype(np.float64)))
        return [{"actions": a} for a in chunk_actions(pos, rot, wn["grip"][t], stats)]

    jobs = [{"demo": f"demo_{d}", "kind": "train"}]
    res = rollout(env_args, str(args.source), jobs, policy, n_envs=1, batch_size=1, max_steps=n_real,
                  executor_cls=UniformBezierExecutor)
    diag, _ = diagnostics(jobs, res, log)
    a = res[0]["actions"][:n_real]
    e_pos = np.abs(a[:, :3] - fit_actions[:n_real, :3]).max()
    e_rot = (Rotation.from_rotvec(a[:, 3:6]).inv() * Rotation.from_rotvec(fit_actions[:n_real, 3:6])).magnitude().max()
    e_grip = np.abs(a[:, 6] - gripper.decode(fit_g, fit_big_g, h, DT * np.arange(1, n_real + 1))).max()
    c0, c1 = max(diag["rollout/c0_pos_mm_p95"], diag["rollout/c0_rot_deg_p95"]), \
        max(diag["rollout/c1_lin_p95"], diag["rollout/c1_ang_p95"])
    ok = max(e_pos, e_rot, e_grip) < args.tol and c0 < 1e3 * args.tol and c1 < args.tol
    print(f"{'PASS' if ok else 'FAIL'} oracle demo_{d}: {n_real} steps, {res[0]['calls']} calls, success {res[0]['success']}; "
          f"commands vs fit pos {e_pos:.2e} m, rot {e_rot:.2e} rad, grip {e_grip:.2e}; "
          f"C0 p95 {diag['rollout/c0_pos_mm_p95']:.2e} mm {diag['rollout/c0_rot_deg_p95']:.2e} deg; "
          f"C1 p95 {diag['rollout/c1_lin_p95']:.2e} m/s {diag['rollout/c1_ang_p95']:.2e} rad/s; "
          f"jerk p95 {diag['rollout/jerk_pos_p95']:.2f} m/s^3 {diag['rollout/jerk_rot_p95']:.2f} rad/s^3", flush=True)
    return ok


def summary(out_file):
    """Print Best and Last-10 test success of the saved results.

    Args:
        out_file (Path): eval.jsonl or eval_nfe<N>.jsonl.
    """
    rows = sorted((json.loads(line) for line in out_file.read_text().splitlines()), key=lambda r: r["step"])
    s = np.array([r["rollout/success_test"] for r in rows])
    best = int(np.argmax(s))
    print(f"{out_file.name}: {len(rows)} checkpoints; Best {s[best]:.2f} (step {rows[best]['step']}); "
          f"Last-10 mean {s[-10:].mean():.3f} (steps {rows[-10:][0]['step']}..{rows[-1]['step']})")


def init_wandb(cfg, run_dir, mode):
    """Attach to the W&B run of the training run as a second writer.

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

    settings = wandb.Settings(mode="shared", x_primary=False, x_label="eval", x_update_finish_state=False) \
        if mode == "online" else wandb.Settings(mode=mode)
    (run_dir / "eval").mkdir(exist_ok=True)
    run = wandb.init(project=cfg["wandb_project"], id=cfg["wandb_id"], resume="allow", dir=str(run_dir / "eval"),
                     settings=settings)
    run.define_metric("rollout/train_step")
    run.define_metric("rollout/*", step_metric="rollout/train_step")
    return run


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
    ap.add_argument("--oracle", type=int, help="replay the g0 fit tokens of this demo index and check them (no model)")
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
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), t_p=cfg["t_p"], dropout=cfg["dropout"])
    done = set()
    if out_file.exists():
        done = {json.loads(line)["step"] for line in out_file.read_text().splitlines()}
    wb = init_wandb(cfg, run_dir, args.wandb)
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
