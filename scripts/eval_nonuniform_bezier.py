"""H56, H64: evaluate relative-pose non-uniform Bézier RFM-T EMA checkpoints with closed-loop Tool Hang rollouts, with cross-chunk
continuity, jerk and timing diagnostics (docs/tool_hang/nonuniform_bezier_rfm_impl.md §2.6). Sampled relative tokens are
mapped to the world frame with the achieved grip-site pose of the latest observation.

Run from the repo root, next to scripts/train_nonuniform_bezier.py (same --run):
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --watch            # each new checkpoint until the last
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --steps 1900000    # one checkpoint
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --max-steps 1000 --wandb disabled   # to eval_steps1000.jsonl
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --summary          # Best and Last-10 of the saved results
    uv run python scripts/eval_nonuniform_bezier.py --oracle 0                               # replay the demo_0 relative windows (no model)
Runaway diagnosis on one checkpoint (per-step and per-call record in <results stem>_<step>.npz), uncapped and capped:
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --steps 1748000 --max-steps 1000 --n-test 200 --save-calls --wandb disabled
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --steps 1748000 --max-steps 1000 --n-test 200 --save-calls --max-exec 8 --wandb disabled
Two executed segments per call instead of the trained m = 3 (to eval_steps1000_m2_n200.jsonl):
    uv run python scripts/eval_nonuniform_bezier.py --run checkpoints/nonuniform-bezier_rel --steps 1900000 --max-steps 1000 --n-test 200 --m 2 --wandb disabled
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

from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets.demos import load_obs
from bezier_rfm.datasets.split import load_stats
from bezier_rfm.eval.metrics import init_wandb_eval, jerk, summary, tracking_gap
from bezier_rfm.eval.rollout import rollout
from bezier_rfm.fitting import bezier
from bezier_rfm.fitting.local_windows import decode_windows
from bezier_rfm.flow_matching import chunk
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.policy.executor import NonUniformBezierExecutor
from bezier_rfm.training import load_params

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
DT = nb.DT


decode_jit = jax.jit(nb.decode_steps, static_argnames="m")


def tokens_to_world(pos, rot, ref_pos, ref_rot, stats):
    """Map normalized relative tokens to world-frame poses.

    Args:
        pos (np.ndarray): Normalized relative positions, shape (n, T_P, 3).
        rot (np.ndarray): Relative rotations, shape (n, T_P, 3, 3).
        ref_pos (np.ndarray): Reference positions, shape (n, 3).
        ref_rot (np.ndarray): Reference rotations, shape (n, 3, 3).
        stats (NonUniformStats): Scales.

    Returns:
        tuple: World positions (n, T_P, 3) in m and rotations (n, T_P, 3, 3), float64.
    """
    return chunk.to_world_poses(nb.unnormalize_pos(pos, stats), np.asarray(rot, np.float64), ref_pos, ref_rot)


def window_actions(pos, rot, grip, tau, cap=nb.MAX_STEPS, m=nb.M):
    """Plan and decode the executed commands of each world-frame window.

    Args:
        pos (np.ndarray): World token positions in m, shape (n, T_P, 3).
        rot (np.ndarray): World token rotations, shape (n, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (n, T_P).
        tau (np.ndarray): tau in s, shape (n, T_P).
        cap (int): Most executed steps per window.
        m (int): Executed segments per window.

    Returns:
        tuple: Per window actions (n_i, 7) (list), tau0 (n,), durations h (n, K), raw durations (n, K), planned steps (n,).
    """
    tau0, h, n, raw = nb.plan_steps(tau, m)
    p, r = jax.device_get(decode_jit(jnp.asarray(pos, jnp.float32), jnp.asarray(rot, jnp.float32), h, tau0, m=m))
    g = nb.decode_grip(grip, h, tau0, m)
    act = chunk.world_poses_to_actions(p, r, np.where(g > 0.0, 1.0, -1.0))
    return [a[:k] for a, k in zip(act, np.minimum(n, cap))], tau0, h, raw, n


def log_entry(pos, rot, grip, h, tau0, raw, tau, n_plan, cap):
    """Build the log record of one executed chunk.

    Args:
        pos (np.ndarray): World token positions in m, shape (T_P, 3).
        rot (np.ndarray): World token rotations, shape (T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (T_P,).
        h (np.ndarray): Durations after the floor, shape (K,).
        tau0 (float): Spline start time, s.
        raw (np.ndarray): Durations before the floor, shape (K,).
        tau (np.ndarray): tau in s, shape (T_P,).
        n_plan (int): Planned steps.
        cap (int): Most executed steps per window.

    Returns:
        tuple: (pos (T_P, 3) in m, rot, grip, h, tau0, raw, tau, planned steps, executed steps).
    """
    return (np.asarray(pos, np.float64), np.asarray(rot, np.float64), np.asarray(grip, np.float64), h, tau0, raw,
            np.asarray(tau, np.float64), int(n_plan), int(min(n_plan, cap)))


def make_policy(model, stats, nfe, key, log, cap=nb.MAX_STEPS, m=nb.M):
    """Build the rollout policy: one sampled relative chunk per request, mapped to world frame, plus inference times.

    Args:
        model (nnx.Module): EMA model in eval mode.
        stats (NonUniformStats): Scales from stats.json.
        nfe (int): Sampler steps.
        key (jax.Array): PRNG key of the prior draws.
        log (dict): Filled per (demo, call) with the log_entry record of the executed chunk.
        cap (int): Most executed steps per call.
        m (int): Executed segments per call.

    Returns:
        tuple: policy(requests) -> list of {"actions": (n_i, 7)}, and the list of call times in s.
    """
    s_r = stats.rot_scale

    @jax.jit
    def run(model, obs, key):
        return nub.sample(model, nub.sample_prior(key, obs.shape[0], s_r), obs / stats.obs_scale, nfe, s_r)

    times, calls = [], [0]

    def policy(requests):
        raw_obs = np.stack([r["obs"] for r in requests])
        t0 = time.perf_counter()
        x = jax.device_get(run(model, jnp.asarray(raw_obs, jnp.float32), jax.random.fold_in(key, calls[0])))
        pos, rot = tokens_to_world(x.pos, x.rot, *chunk.ref_pose_from_obs(raw_obs[:, -1]), stats)
        tau = nb.unnormalize_tau(x.tau, stats)
        actions, tau0, h, raw, n = window_actions(pos, rot, x.grip, tau, cap, m)
        times.append(time.perf_counter() - t0)
        calls[0] += 1
        for i, r in enumerate(requests):
            # Padded requests repeat the last one; keep the first, executed, sample.
            log.setdefault((r["demo"], r["call"]), log_entry(pos[i], rot[i], x.grip[i], h[i], tau0[i], raw[i], tau[i], n[i], cap))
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


def evaluate(path, model, stats, args, env_args, nfe, calls_path=None):
    """Run all test and training-start episodes for one checkpoint.

    Args:
        path (Path): EMA checkpoint.
        model (nnx.Module): Model with the run's structure.
        stats (NonUniformStats): Scales.
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).
        nfe (int): Sampler steps.
        calls_path (Path): If given, the per-step and per-call record is written there (save_calls).

    Returns:
        dict: Scalar results of the checkpoint.
    """
    load_params(model, path)
    model.eval()
    log = {}
    policy, times = make_policy(model, stats, nfe, jax.random.PRNGKey(args.seed), log, args.max_exec, args.m)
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


def replay(args, env_args, w, wn, stats, n_steps, live):
    """Replay the relative windows of one demo, mapped to world frame with the dataset or the live reference pose.

    Args:
        args (Namespace): Command-line arguments.
        env_args (str): Environment metadata (absolute OSC controller).
        w (dict): Windows from load_windows (with ref_pos, ref_rot).
        wn (dict): Normalized windows.
        stats (NonUniformStats): Scales.
        n_steps (int): Replayed steps.
        live (bool): Map with the reference pose of the live observation instead of the dataset one.

    Returns:
        tuple: Rollout result (dict), log of executed chunks (dict), per call the live-vs-dataset reference gap (pos m, rot rad).
    """
    n_win = len(w["t"])
    tau = nb.unnormalize_tau(wn["tau"], stats)
    log, drift = {}, []

    def policy(requests):
        # A call at step k uses the window anchored at row k; tau0 = 0 windows start at the current command.
        t = np.minimum([r["step"] for r in requests], n_win - 1)
        live_p, live_r = chunk.ref_pose_from_obs(np.stack([r["obs"][-1] for r in requests]))
        ref_p, ref_r = (live_p, live_r) if live else (w["ref_pos"][t], w["ref_rot"][t])
        pos, rot = tokens_to_world(wn["pos"][t], wn["rot"][t], ref_p, ref_r, stats)
        actions, tau0, hh, raw, n = window_actions(pos, rot, wn["grip"][t], tau[t])
        for i, r in enumerate(requests):
            if (r["demo"], r["call"]) not in log:
                drift.append((np.linalg.norm(live_p[i] - w["ref_pos"][t[i]]),
                              Rotation.from_matrix(live_r[i].T @ w["ref_rot"][t[i]]).magnitude()))
                log[(r["demo"], r["call"])] = log_entry(pos[i], rot[i], wn["grip"][t[i]], hh[i], tau0[i], raw[i], tau[t[i]],
                                                        n[i], nb.MAX_STEPS)
        return [{"actions": a} for a in actions]

    res = rollout(env_args, str(args.source), [{"demo": f"demo_{args.oracle}", "kind": "train"}], policy, n_envs=1,
                  batch_size=1, max_steps=n_steps, executor_cls=NonUniformBezierExecutor)
    return res[0], log, np.array(drift)


def oracle(args, cfg, env_args):
    """Replay the relative windows of one demo through the evaluator's mapping, planning, decode and executor, and check them.

    Args:
        args (Namespace): Command-line arguments.
        cfg (dict): Config with data and fits_dir.
        env_args (str): Environment metadata (absolute OSC controller).

    Returns:
        bool: True if all checks of the dataset-reference replay pass.
    """
    d = args.oracle
    fits_dir = Path(args.fits_dir or cfg["fits_dir"])
    obs = load_obs(cfg["data"], [d])
    w = nb.load_windows(fits_dir, obs, [d])
    stats = nb.fit_stats(obs, w)
    wn = nb.normalize(w, stats)
    # Reference: the fit-side decode of the world-frame window at each anchor (float64 tokens, no normalization).
    with h5py.File(fits_dir / f"demo_{d}.hdf5", "r") as f:
        p_ref, r_ref, g_ref, n_ref = decode_windows(*(f[k][()].astype(np.float64) for k in ("pos", "rot", "grip", "tau")), nb.M)
    # Tail-free fits end with partial windows, whose masked suffix this decode does not define; replay only the full windows.
    n_full = int(w["valid_mask"].all(1).sum())
    n_steps = min(n_full, args.oracle_steps or n_full)
    jobs = [{"demo": f"demo_{d}", "kind": "train"}]

    # 1. Dataset reference: the commands must equal the world-frame fit decode.
    res, log, drift = replay(args, env_args, w, wn, stats, n_steps, live=False)
    diag, _, _, _ = diagnostics(jobs, [res], log)
    a, starts = res["actions"], res["call_steps"]
    e_pos = e_rot = 0.0
    n_grip = bad_steps = 0
    for i, s in enumerate(starts):
        # Commands of call i run from its start to the next call (or the end of the replay).
        k = (starts[i + 1] if i + 1 < len(starts) else len(a)) - s
        bad_steps += int(i + 1 < len(starts) and k != n_ref[s])
        e_pos = max(e_pos, np.abs(a[s:s + k, :3] - p_ref[s, :k]).max())
        rel = Rotation.from_rotvec(a[s:s + k, 3:6]).inv() * Rotation.from_matrix(r_ref[s, :k])
        e_rot = max(e_rot, rel.magnitude().max())
        n_grip += int(np.sum(a[s:s + k, 6] != np.where(g_ref[s, :k] > 0.0, 1.0, -1.0)))
    ok = max(e_pos, e_rot) < args.tol and n_grip == 0 and bad_steps == 0
    print(f"{'PASS' if ok else 'FAIL'} oracle demo_{d} (dataset ref): {len(a)} steps, {len(starts)} calls "
          f"({diag['rollout/steps_per_call_mean']:.2f} steps/call, {bad_steps} calls with steps != plan), success {res['success']}; "
          f"commands vs window decode pos {e_pos:.2e} m, rot {e_rot:.2e} rad, grip mismatches {n_grip}; "
          f"C0 p95 {diag['rollout/c0_pos_mm_p95']:.2f} mm {diag['rollout/c0_rot_deg_p95']:.3f} deg; "
          f"jerk p95 {diag['rollout/jerk_pos_p95']:.2f} m/s^3 {diag['rollout/jerk_rot_p95']:.2f} rad/s^3", flush=True)
    print(f"  live vs dataset reference per call: pos p50 {1e3 * np.median(drift[:, 0]):.2f} p95 "
          f"{1e3 * np.percentile(drift[:, 0], 95):.2f} max {1e3 * drift[:, 0].max():.2f} mm, rot p50 "
          f"{np.degrees(np.median(drift[:, 1])):.3f} p95 {np.degrees(np.percentile(drift[:, 1], 95)):.3f} max "
          f"{np.degrees(drift[:, 1].max()):.3f} deg", flush=True)

    # 2. Live reference (deployment mapping): success only.
    res, log, drift = replay(args, env_args, w, wn, stats, n_steps, live=True)
    diag, _, _, _ = diagnostics(jobs, [res], log)
    print(f"INFO oracle demo_{d} (live ref): {len(res['actions'])} steps, {res['calls']} calls, success {res['success']} "
          f"(first at {res['first_success_step']}); live vs dataset reference pos p95 {1e3 * np.percentile(drift[:, 0], 95):.2f} "
          f"max {1e3 * drift[:, 0].max():.2f} mm, rot p95 {np.degrees(np.percentile(drift[:, 1], 95)):.3f} max "
          f"{np.degrees(drift[:, 1].max()):.3f} deg; C0 p95 {diag['rollout/c0_pos_mm_p95']:.2f} mm "
          f"{diag['rollout/c0_rot_deg_p95']:.3f} deg", flush=True)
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
    ap.add_argument("--oracle", type=int, help="replay the relative windows of this demo index and check them (no model)")
    ap.add_argument("--oracle-steps", type=int, help="--oracle: replay only this many steps (default: the whole demo)")
    ap.add_argument("--config", default="configs/tool_hang_local_tau0_c15_lowtau.json", help="data paths for --oracle")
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
    stats, _ = load_stats(run_dir / "stats.json", cls=nub.NonUniformStats)
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_in=11, tok_out=8, t_p=cfg["t_p"], dropout=cfg["dropout"])
    done = set()
    if out_file.exists():
        done = {json.loads(line)["step"] for line in out_file.read_text().splitlines()}
    wb = init_wandb_eval(cfg, run_dir, args.wandb)
    last = cfg["steps"]

    while True:
        saved = {int(re.findall(r"\d+", p.name)[0]): p for p in run_dir.glob("ema_*.pkl")}
        todo = sorted(s for s in saved if s not in done and (not args.steps or s in args.steps))
        for step in todo:
            calls_path = run_dir / f"{name}_{step:07d}.npz" if args.save_calls else None
            r = evaluate(saved[step], model, stats, args, env_args, nfe, calls_path)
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
