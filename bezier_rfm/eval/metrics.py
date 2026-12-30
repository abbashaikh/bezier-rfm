"""Closed-loop evaluation metrics and result logging shared by the evaluation scripts."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.fitting import CONTROL_DT as DT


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


def _pose_gap(a, b):
    """Return the position gap in mm and the rotation gap in deg between two actions (7,)."""
    rot = (Rotation.from_rotvec(a[3:6]).inv() * Rotation.from_rotvec(b[3:6])).magnitude()
    return 1e3 * np.linalg.norm(a[:3] - b[:3]), np.degrees(rot)


def chunk_c0(chunks):
    """Measure same-step pose jumps between consecutive dense chunks (token j of a call at step k is for step k - 1 + j).

    Args:
        chunks (list): Per call, absolute actions (T_P, 7), in call order.

    Returns:
        np.ndarray: Per boundary [c0 pos mm, c0 rot deg, c0start pos mm, c0start rot deg], shape (calls - 1, 4).
    """
    out = []
    for a0, a1 in zip(chunks[:-1], chunks[1:]):
        # c0: old continuation a0[9] vs new first executed a1[1] (step k + 8); c0start: old last executed a0[8] vs new
        # start token a1[0] (step k + 7), as the spline c0 (q3 of the old chunk vs q0 of the new one).
        out.append([*_pose_gap(a0[9], a1[1]), *_pose_gap(a0[8], a1[0])])
    return np.array(out).reshape(-1, 4)


def chunk_diagnostics(jobs, results, log):
    """Summarize tracking gap, cross-chunk c0 and jerk of dense-chunk rollouts.

    Args:
        jobs (list): Episode dicts with demo.
        results (list): Rollout results, in job order.
        log (dict): Per call absolute actions (T_P, 7) keyed by (demo, call).

    Returns:
        tuple: Scalar results (dict) and per-episode results (list of dict).
    """
    gaps = [tracking_gap(r) for r in results]
    cont = [chunk_c0([log[(j["demo"], c)] for c in range(r["calls"])]) for j, r in zip(jobs, results)]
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
    for i, name in enumerate(("c0_pos_mm", "c0_rot_deg", "c0start_pos_mm", "c0start_rot_deg")):
        out[f"rollout/{name}_mean"] = float(c[:, i].mean()) if len(c) else 0.0
        out[f"rollout/{name}_p95"] = float(np.percentile(c[:, i], 95)) if len(c) else 0.0
    eps = [{"gap_pos_mm_max": float(g[0].max()), "gap_rot_deg_max": float(g[1].max()),
            "c0_pos_mm_max": float(k[:, 0].max()) if len(k) else 0.0,
            "jerk_pos_p95": float(np.percentile(jk[0], 95)), "jerk_rot_p95": float(np.percentile(jk[1], 95))}
           for g, k, jk in zip(gaps, cont, jerks)]
    return out, eps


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


def init_wandb_eval(cfg, run_dir, mode):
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
