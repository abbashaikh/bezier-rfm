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
