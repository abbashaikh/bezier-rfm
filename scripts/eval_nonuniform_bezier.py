"""H56: evaluate non-uniform Bézier RFM-T EMA checkpoints with closed-loop Tool Hang rollouts, with cross-chunk
continuity, jerk and timing diagnostics (docs/tool_hang/nonuniform_bezier_rfm_impl.md §2.6).

Run from the repo root, next to scripts/train_nonuniform_bezier.py (same --run):
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/h56 --watch            # each new checkpoint until the last
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/h56 --steps 1900000    # one checkpoint
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/h56 --max-steps 1000 --wandb disabled   # to eval_steps1000.jsonl
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/h56 --summary          # Best and Last-10 of the saved results
    uv run python scripts/eval_nonuniform_bezier.py --oracle 0                               # replay the demo_0 fit tokens (Stage 1b)
Runaway diagnosis on one checkpoint (per-step and per-call record in <results stem>_<step>.npz), uncapped and capped:
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier --steps 1748000 --max-steps 1000 --n-test 200 --save-calls --wandb disabled
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier --steps 1748000 --max-steps 1000 --n-test 200 --save-calls --max-exec 8 --wandb disabled
Two executed segments per call instead of the trained m = 3 (to eval_steps1000_m2_n200.jsonl):
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier --steps 1900000 --max-steps 1000 --n-test 200 --m 2 --wandb disabled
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_uniform_bezier import init_wandb, jerk, summary, to_metres, tracking_gap

from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.datasets.uniform_bezier_loader import load_obs
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.fitting import bezier, gripper
from bezier_rfm.flow_matching import chunk
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
DT = nb.DT


class NonUniformBezierExecutor:
    """Execute the decoded steps of each chunk (1 .. MAX_STEPS): decoded step i (t + 0.05 (i + 1)) is sent at step k + i."""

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

    def extra_request(self):
        """Add the current step to each request (used by the oracle).

        Returns:
            dict: step (int).
        """
        return {"step": self.k}

    def step(self, window, last=False):
        """Take all decoded steps of a chunk and move k by their number.

        Args:
            window (dict): actions, shape (n, 7).
            last (bool): Unused (rollout interface).

        Returns:
            tuple: Command indices (n,) and absolute actions (n, 7).
        """
        actions = np.asarray(window["actions"], float)
        idx = np.arange(self.k, self.k + len(actions))
        self.k += len(actions)
        return idx, actions


decode_jit = jax.jit(nb.decode_steps, static_argnames="m")


def window_actions(pos, rot, grip, tau, stats, cap=nb.MAX_STEPS, m=nb.M):
    """Plan and decode the executed commands of each window.

    Args:
        pos (np.ndarray): Normalized token positions, shape (n, T_P, 3).
        rot (np.ndarray): Token rotations, shape (n, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (n, T_P).
        tau (np.ndarray): tau in s, shape (n, T_P).
        stats (NonUniformStats): Scales.
        cap (int): Most executed steps per window.
        m (int): Executed segments per window.

    Returns:
        tuple: Per window actions (n_i, 7) (list), tau0 (n,), durations h (n, K), raw durations (n, K), planned steps (n,).
    """
    tau0, h, n, raw = nb.plan_steps(tau, m)
    p, r = jax.device_get(decode_jit(jnp.asarray(pos, jnp.float32), jnp.asarray(rot, jnp.float32), h, tau0, m=m))
    g = nb.decode_grip(grip, h, tau0, m)
    act = chunk.to_actions(chunk.ChunkState(p, r, np.where(g > 0.0, 1.0, -1.0)), stats)
    return [a[:k] for a, k in zip(act, np.minimum(n, cap))], tau0, h, raw, n


def log_entry(pos, rot, grip, h, tau0, raw, tau, n_plan, cap, stats):
    """Build the log record of one executed chunk.

    Args:
        pos (np.ndarray): Normalized token positions, shape (T_P, 3).
        rot (np.ndarray): Token rotations, shape (T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (T_P,).
        h (np.ndarray): Durations after the floor, shape (K,).
        tau0 (float): Spline start time, s.
        raw (np.ndarray): Durations before the floor, shape (K,).
        tau (np.ndarray): tau in s, shape (T_P,).
        n_plan (int): Planned steps.
        cap (int): Most executed steps per window.
        stats (NonUniformStats): Scales.

    Returns:
        tuple: (pos (T_P, 3) in m, rot, grip, h, tau0, raw, tau, planned steps, executed steps).
    """
    return (to_metres(pos, stats), np.asarray(rot, np.float64), np.asarray(grip, np.float64), h, tau0, raw,
            np.asarray(tau, np.float64), int(n_plan), int(min(n_plan, cap)))


def make_policy(model, stats, nfe, key, log, cap=nb.MAX_STEPS, m=nb.M, fix_tau0=False):
    """Build the rollout policy: one sampled chunk per request, plus a log of inference times.

    Args:
        model (nnx.Module): EMA model in eval mode.
        stats (NonUniformStats): Scales from stats.json.
        nfe (int): Sampler steps.
        key (jax.Array): PRNG key of the prior draws.
        log (dict): Filled per (demo, call) with the log_entry record of the executed chunk.
        cap (int): Most executed steps per call.
        m (int): Executed segments per call.
        fix_tau0 (bool): Hold tau of token 1 at 0 (runs trained on local tau0 = 0 windows).

    Returns:
        tuple: policy(requests) -> list of {"actions": (n_i, 7)}, and the list of call times in s.
    """
    @jax.jit
    def run(model, obs, key):
        return nub.sample(model, nub.sample_prior(key, obs.shape[0], fix_tau0), obs / stats.obs_scale, nfe, fix_tau0)

    times, calls = [], [0]

    def policy(requests):
        obs = jnp.asarray(np.stack([r["obs"] for r in requests]), jnp.float32)
        t0 = time.perf_counter()
        x = jax.device_get(run(model, obs, jax.random.fold_in(key, calls[0])))
        tau = nb.unnormalize_tau(x.tau, stats)
        actions, tau0, h, raw, n = window_actions(x.pos, x.rot, x.grip, tau, stats, cap, m)
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        for i, r in enumerate(requests):
            # Padded requests repeat the last one; keep the first, executed, sample.
            log.setdefault((r["demo"], r["call"]),
                           log_entry(x.pos[i], x.rot[i], x.grip[i], h[i], tau0[i], raw[i], tau[i], n[i], cap, stats))
        return [{"actions": a} for a in actions]

    return policy, times


@jax.jit
def _pose_vel(pos, rot, h, t):
    # Pose and body velocity of each chunk's curve at one spline time; the dummy H1[4] = q[4] as in decode_steps.
    def one(p, r, hh, tt):
        c = bezier.Controls(p[nb.KNOTS], r[nb.KNOTS], jnp.concatenate([p[nb.HANDLES], p[-1:]]),
                            jnp.concatenate([r[nb.HANDLES], r[-1:]]))
        x, rr = bezier.decode(c, hh, tt[None])
        v, w = bezier.velocity(c, hh, tt[None])
        return x[0], rr[0], v[0], w[0]

    return jax.vmap(one)(pos, rot, h, t)


def continuity(chunks, call_steps, m=nb.M, bucket=512):
    """Measure the C0 and C1 gaps between consecutive chunks of each episode, both evaluated at the replan time.

    Args:
        chunks (list): Per episode, per call the log_entry record, in call order.
        call_steps (list): Per episode, step k of each call, shape (calls,).
        m (int): Executed segments per call.
        bucket (int): Boundaries are padded to a multiple of this, so the jitted evaluation compiles rarely.

    Returns:
        list: Per episode, [pos mm, rot deg, lin m/s, ang rad/s] per boundary, shape (calls - 1, 4).
    """
    pos, rot, h, s, n_b = [], [], [], [], []
    for ch, ks in zip(chunks, call_steps):
        n_b.append(max(len(ch) - 1, 0))
        if len(ch) < 2:
            continue
        p, r = np.stack([c[0] for c in ch]), np.stack([c[1] for c in ch])
        hh, tau0 = np.stack([c[3] for c in ch]), np.array([c[4] for c in ch])
        # Call a, made at step k_a, is evaluated at the next call's time t_replan = 0.05 (k_b - k_a); call b at its own t_now.
        s_prev = np.clip(DT * np.diff(ks) - tau0[:-1], 0.0, hh[:-1, :m].sum(1))
        pos += [p[:-1], p[1:]]
        rot += [r[:-1], r[1:]]
        h += [hh[:-1], hh[1:]]
        s += [s_prev, -tau0[1:]]
    if not pos:
        return [np.zeros((0, 4)) for _ in chunks]
    # Rows: all previous chunks of all episodes, then all next chunks, in the same order.
    pos = np.concatenate(pos[0::2] + pos[1::2])
    rot, h, s = (np.concatenate(x[0::2] + x[1::2]) for x in (rot, h, s))
    n, pad = len(s) // 2, (-len(s)) % bucket
    x, rr, v, w = (np.asarray(a, np.float64)[:len(s)] for a in _pose_vel(
        *(np.concatenate([a, np.repeat(a[-1:], pad, 0)]).astype(np.float32) for a in (pos, rot, h, s))))
    c0_pos = 1e3 * np.linalg.norm(x[n:] - x[:n], axis=1)
    c0_rot = np.degrees(Rotation.from_matrix(np.swapaxes(rr[:n], 1, 2) @ rr[n:]).magnitude())
    gaps = np.stack([c0_pos, c0_rot, np.linalg.norm(v[n:] - v[:n], axis=1), np.linalg.norm(w[n:] - w[:n], axis=1)], 1)
    return np.split(gaps, np.cumsum(n_b)[:-1])


def diagnostics(jobs, results, log, m=nb.M):
    """Summarize tracking gap, cross-chunk continuity, jerk and chunk timing over all episodes.

    Args:
        jobs (list): Episode dicts with demo.
        results (list): Rollout results, in job order.
        log (dict): Executed chunks keyed by (demo, call).
        m (int): Executed segments per call.

    Returns:
        tuple: Scalar results (dict), per-episode results (list of dict), and per episode the chunks (list) and
            boundary gaps (list of (calls - 1, 4)).
    """
    gaps = [tracking_gap(r) for r in results]
    chunks = [[log[(j["demo"], c)] for c in range(r["calls"])] for j, r in zip(jobs, results)]
    cont = continuity(chunks, [r["call_steps"] for r in results], m)
    jerks = [jerk(r["actions"]) for r in results]
    c = np.concatenate(cont)
    lin, ang = np.concatenate([j[0] for j in jerks]), np.concatenate([j[1] for j in jerks])
    h = np.concatenate([np.stack([x[3] for x in ch]) for ch in chunks])
    raw = np.concatenate([np.stack([x[5] for x in ch]) for ch in chunks])
    n_plan = np.concatenate([[x[7] for x in ch] for ch in chunks])
    n_exec = np.concatenate([[x[8] for x in ch] for ch in chunks])
    steps = np.concatenate([np.diff(np.r_[r["call_steps"], r["steps"]]) for r in results])
    test_fail = [not r["success"] and j["kind"] == "test" for j, r in zip(jobs, results)]
    out = {
        "rollout/capped_calls": int(np.sum(n_plan > n_exec)),
        "rollout/capped_frac": float(np.mean(n_plan > n_exec)),
        "rollout/planned_steps_mean": float(n_plan.mean()),
        "rollout/h_raw_min": float(raw.min()),
        "rollout/h_raw_max": float(raw.max()),
        "rollout/h_min": float(h.min()),
        "rollout/h_max": float(h.max()),
        "rollout/runaway_test": int(sum(f and g[0].max() > 100.0 for f, g in zip(test_fail, gaps))),
        "rollout/runaway_rot_test": int(sum(f and g[1].max() > 30.0 for f, g in zip(test_fail, gaps))),
        "rollout/gap_pos_mm_mean": float(np.mean([g[0].mean() for g in gaps])),
        "rollout/gap_pos_mm_max": float(max(g[0].max() for g in gaps)),
        "rollout/gap_rot_deg_mean": float(np.mean([g[1].mean() for g in gaps])),
        "rollout/gap_rot_deg_max": float(max(g[1].max() for g in gaps)),
        "rollout/jerk_pos_p95": float(np.percentile(lin, 95)),
        "rollout/jerk_rot_p95": float(np.percentile(ang, 95)),
        "rollout/steps_per_call_mean": float(steps.mean()),
        "rollout/h_floor_frac": float(np.mean(raw < nb.H_FLOOR)),
        "rollout/h_nonpos_frac": float(np.mean(raw <= 0.0)),
        **{f"rollout/h{k}_p{q}": float(np.percentile(h[:, k], q)) for k in range(nb.K) for q in (5, 50, 95)},
    }
    for i, name in enumerate(("c0_pos_mm", "c0_rot_deg", "c1_lin", "c1_ang")):
        out[f"rollout/{name}_mean"] = float(c[:, i].mean()) if len(c) else 0.0
        out[f"rollout/{name}_p95"] = float(np.percentile(c[:, i], 95)) if len(c) else 0.0
    eps = [{"gap_pos_mm_max": float(g[0].max()), "gap_rot_deg_max": float(g[1].max()),
            "c0_pos_mm_max": float(k[:, 0].max()) if len(k) else 0.0, "c1_lin_max": float(k[:, 2].max()) if len(k) else 0.0,
            "jerk_pos_p95": float(np.percentile(jk[0], 95)), "jerk_rot_p95": float(np.percentile(jk[1], 95)),
            "capped_calls": int(sum(x[7] > x[8] for x in ch))}
           for g, k, jk, ch in zip(gaps, cont, jerks, chunks)]
    return out, eps, chunks, cont


def save_calls(path, jobs, results, chunks, cont):
    """Write the per-step and per-call record of every episode to one npz file.

    Args:
        path (Path): Output .npz file.
        jobs (list): Episode dicts with demo and kind.
        results (list): Rollout results, in job order.
        chunks (list): Per episode, per call the log_entry record.
        cont (list): Per episode, boundary gaps (calls - 1, 4).
    """
    step_rows, call_rows = [], []
    for e, (r, ch, k) in enumerate(zip(results, chunks, cont)):
        g_pos, g_rot = tracking_gap(r)
        n = len(r["actions"])
        step_rows.append({"ep": np.full(n, e), "k": np.arange(n), "action": r["actions"],
                          "achieved_pos": r["achieved_pos"][:n],
                          "achieved_rotvec": Rotation.from_matrix(r["achieved_rot"][:n]).as_rotvec(),
                          "gap_pos_mm": g_pos, "gap_rot_deg": g_rot, "phases": r["phases"][:n]})
        nc = len(ch)
        call_rows.append({
            "ep": np.full(nc, e), "call": np.arange(nc), "k": r["call_steps"],
            "tau": np.stack([x[6] for x in ch]), "h": np.stack([x[3] for x in ch]), "h_raw": np.stack([x[5] for x in ch]),
            "tau0": np.array([x[4] for x in ch]), "n_plan": np.array([x[7] for x in ch]),
            "n_exec": np.array([x[8] for x in ch]), "tok_pos": np.stack([x[0] for x in ch]),
            "tok_rotvec": Rotation.from_matrix(np.stack([x[1] for x in ch]).reshape(-1, 3, 3)).as_rotvec().reshape(nc, -1, 3),
            "tok_grip": np.stack([x[2] for x in ch]),
            # Gaps at the boundary into this call (C0 mm, deg; C1 m/s, rad/s); NaN for the first call.
            "boundary": np.concatenate([np.full((1, 4), np.nan), k]) if nc else np.zeros((0, 4))})
    cat = lambda rows, key: np.concatenate([d[key] for d in rows])
    np.savez_compressed(
        path,
        ep_start=np.array([str(j["demo"]) for j in jobs]), ep_kind=np.array([j["kind"] for j in jobs]),
        ep_success=np.array([r["success"] for r in results]),
        ep_first=np.array([-1 if r["first_success_step"] is None else r["first_success_step"] for r in results]),
        ep_steps=np.array([r["steps"] for r in results]),
        **{f"step_{key}": cat(step_rows, key) for key in step_rows[0]},
        **{f"call_{key}": cat(call_rows, key) for key in call_rows[0]})
    print(f"wrote {path}", flush=True)


def evaluate(path, model, stats, args, env_args, nfe, calls_path=None, fix_tau0=False):
    """Run all test and training-start episodes for one checkpoint.

    Args:
        path (Path): EMA checkpoint.
        model (nnx.Module): Model with the run's structure.
        stats (NonUniformStats): Scales.
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).
        nfe (int): Sampler steps.
        calls_path (Path): If given, the per-step and per-call record is written there (save_calls).
        fix_tau0 (bool): Hold tau of token 1 at 0 while sampling.

    Returns:
        dict: Scalar results of the checkpoint.
    """
    load_params(model, path)
    model.eval()
    log = {}
    policy, times = make_policy(model, stats, nfe, jax.random.PRNGKey(args.seed), log, args.max_exec, args.m, fix_tau0)
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    jobs += [{"demo": f"demo_{i}", "kind": "train"} for i in range(args.n_train)]
    t0 = time.time()
    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, executor_cls=NonUniformBezierExecutor)
    diag, eps, chunks, cont = diagnostics(jobs, results, log, args.m)
    if calls_path is not None:
        save_calls(calls_path, jobs, results, chunks, cont)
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
    """Replay the fit tokens of one demo through the evaluator's planning, decode and executor, and check the commands.

    Args:
        args (Namespace): Command-line arguments.
        cfg (dict): Config with data and fits_dir.
        env_args (str): Environment metadata (absolute OSC controller).

    Returns:
        bool: True if all checks pass.
    """
    d = args.oracle
    fits_dir = Path(args.fits_dir or cfg["fits_dir"])
    obs = load_obs(cfg["data"], [d])
    # One repeated observation row adds the window at t = L - 1, so a call at the last real step has tokens too.
    w = nb.make_windows([np.concatenate([obs[0], obs[0][-1:]])], nb.load_fits(fits_dir, [d]), [d])
    stats = nb.fit_stats(obs, w)
    wn = nb.normalize(w, stats)
    tau = nb.unnormalize_tau(wn["tau"], stats)
    with h5py.File(fits_dir / f"demo_{d}_g0.hdf5", "r") as f:
        fit_actions, n_real = f["actions"][()], int(f.attrs["n_real"])
        fit_g, fit_big_g, h = f["grip_g"][()], f["grip_G"][()], f["h"][()]
    log = {}

    def policy(requests):
        # Call at step k uses window row t = k of this demo.
        t = np.array([r["step"] for r in requests])
        actions, tau0, hh, raw, n = window_actions(wn["pos"][t], wn["rot"][t], wn["grip"][t], tau[t], stats)
        for i, r in enumerate(requests):
            log.setdefault((r["demo"], r["call"]), log_entry(wn["pos"][t[i]], wn["rot"][t[i]], wn["grip"][t[i]], hh[i],
                                                             tau0[i], raw[i], tau[t[i]], n[i], nb.MAX_STEPS, stats))
        return [{"actions": a} for a in actions]

    jobs = [{"demo": f"demo_{d}", "kind": "train"}]
    res = rollout(env_args, str(args.source), jobs, policy, n_envs=1, batch_size=1, max_steps=n_real,
                  executor_cls=NonUniformBezierExecutor)
    diag, _, _, _ = diagnostics(jobs, res, log)
    a = res[0]["actions"][:n_real]
    e_pos = np.abs(a[:, :3] - fit_actions[:n_real, :3]).max()
    e_rot = (Rotation.from_rotvec(a[:, 3:6]).inv() * Rotation.from_rotvec(fit_actions[:n_real, 3:6])).magnitude().max()
    g_ref = np.where(gripper.decode(fit_g, fit_big_g, h, DT * np.arange(1, n_real + 1)) > 0.0, 1.0, -1.0)
    n_grip = int(np.sum(a[:, 6] != g_ref))
    c0, c1 = max(diag["rollout/c0_pos_mm_p95"], diag["rollout/c0_rot_deg_p95"]), \
        max(diag["rollout/c1_lin_p95"], diag["rollout/c1_ang_p95"])
    # C1 inside a segment comes from float32 jacfwd (about 2e-6 m/s here; below 1e-11 in float64), hence 10 tol.
    ok = max(e_pos, e_rot) < args.tol and n_grip == 0 and c0 < 1e3 * args.tol and c1 < 10 * args.tol
    print(f"{'PASS' if ok else 'FAIL'} oracle demo_{d}: {n_real} steps, {res[0]['calls']} calls "
          f"({diag['rollout/steps_per_call_mean']:.2f} steps/call), success {res[0]['success']}; "
          f"commands vs fit pos {e_pos:.2e} m, rot {e_rot:.2e} rad, grip mismatches {n_grip}; "
          f"C0 p95 {diag['rollout/c0_pos_mm_p95']:.2e} mm {diag['rollout/c0_rot_deg_p95']:.2e} deg; "
          f"C1 p95 {diag['rollout/c1_lin_p95']:.2e} m/s {diag['rollout/c1_ang_p95']:.2e} rad/s; "
          f"jerk p95 {diag['rollout/jerk_pos_p95']:.2f} m/s^3 {diag['rollout/jerk_rot_p95']:.2f} rad/s^3", flush=True)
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
    ap.add_argument("--oracle", type=int, help="replay the fit tokens of this demo index and check them (no model)")
    ap.add_argument("--config", default="configs/tool_hang_nonuniform_bezier.json", help="data paths for --oracle")
    ap.add_argument("--fits-dir", help="fit directory for --oracle (overrides the config)")
    ap.add_argument("--tol", type=float, default=1e-6, help="--oracle tolerance")
    ap.add_argument("--max-exec", type=int, default=nb.MAX_STEPS,
                    help=f"most executed steps per call (default {nb.MAX_STEPS}: no extra cap); results go to *_cap<N>.jsonl")
    ap.add_argument("--m", type=int, default=nb.M, help=f"executed segments per call (default {nb.M}, as trained); results go to *_m<N>.jsonl")
    ap.add_argument("--save-calls", action="store_true",
                    help="write the per-step and per-call record of each checkpoint to <results stem>_<step>.npz")
    args = ap.parse_args()
    if not 1 <= args.m <= nb.K - 1:
        # Segment K - 1 has a dummy end handle (decode_steps), so it is never executed.
        ap.error(f"--m must be in 1 .. {nb.K - 1}")
    if not 1 <= args.max_exec <= nb.MAX_STEPS:
        ap.error(f"--max-exec must be in 1 .. {nb.MAX_STEPS}")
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
    # Settings that change the results get their own file, so they never mix with (or are skipped by) the default runs.
    name += "" if args.max_steps == 700 else f"_steps{args.max_steps}"
    name += "" if args.m == nb.M else f"_m{args.m}"
    name += "" if args.max_exec == nb.MAX_STEPS else f"_cap{args.max_exec}"
    name += "" if args.n_test == 50 else f"_n{args.n_test}"
    name += "_calls" if args.save_calls else ""
    out_file = run_dir / (name + ".jsonl")
    if args.summary:
        summary(out_file)
        return
    if nfe != cfg["nfe"] and args.wandb != "disabled":
        # The W&B keys have no NFE, so another NFE would overwrite the curves of the training run.
        ap.error("--nfe other than the config's needs --wandb disabled")
    if name != "eval" and args.wandb != "disabled":
        ap.error("--max-steps other than 700, --m, --max-exec, --n-test other than 50 and --save-calls need --wandb disabled")
    stats, _ = wl.load_stats(run_dir / "stats.json", cls=nub.NonUniformStats)
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_in=11, tok_out=8, t_p=cfg["t_p"], dropout=cfg["dropout"])
    done = set()
    if out_file.exists():
        done = {json.loads(line)["step"] for line in out_file.read_text().splitlines()}
    wb = init_wandb(cfg, run_dir, args.wandb)
    last = cfg["steps"]

    while True:
        saved = {int(re.findall(r"\d+", p.name)[0]): p for p in run_dir.glob("ema_*.pkl")}
        todo = sorted(s for s in saved if s not in done and (not args.steps or s in args.steps))
        for step in todo:
            calls_path = run_dir / f"{name}_{step:07d}.npz" if args.save_calls else None
            r = evaluate(saved[step], model, stats, args, env_args, nfe, calls_path, cfg.get("fix_tau0", False))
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
                  f"| {r['rollout/steps_per_call_mean']:.2f} steps/call ({r['rollout/planned_steps_mean']:.2f} planned), "
                  f"capped {r['rollout/capped_calls']} calls ({r['rollout/capped_frac']:.3f}), "
                  f"h raw [{r['rollout/h_raw_min']:.3f}, {r['rollout/h_raw_max']:.3f}] s, h floor {r['rollout/h_floor_frac']:.3f} "
                  f"| runaways (test, gap > 100 mm) {r['rollout/runaway_test']}, rot > 30 deg {r['rollout/runaway_rot_test']} "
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
