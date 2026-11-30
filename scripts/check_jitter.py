"""H37: compare Stage 2 models on ground-truth poses and on Stage 1 samples (plan.md 11, pose jitter).

Run from the repo root:
    uv run python scripts/check_jitter.py --pose-run checkpoints/h36_pose \
        --timing-runs checkpoints/h36_timing_logT checkpoints/h37_timing_jitter
"""

import argparse
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.flow_matching import spline
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.models.two_stage import PoseRFM, TimingGripperNet
from bezier_rfm.training import load_params


def latest(run_dir):
    """Return the path of the latest EMA checkpoint of a run.

    Args:
        run_dir (Path): Run directory.

    Returns:
        Path: Checkpoint path.
    """
    return max(run_dir.glob("ema_*.pkl"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))


def pose_gap(x, gt):
    """Compute the median position and rotation gaps of knots and handles.

    Args:
        x (ts.PoseState): Poses, pos (n, 2K, 3), rot (n, 2K, 3, 3).
        gt (ts.PoseState): Ground-truth poses, same shapes.

    Returns:
        dict: Median gaps in mm and deg for knots and handles.
    """
    dp = np.linalg.norm(np.asarray(x.pos - gt.pos), axis=-1) * 1e3
    da = np.degrees(spline._angle(np.asarray(gt.rot, float), np.asarray(x.rot, float)))
    k = ts.K
    return {"knot_mm": np.median(dp[:, :k]), "handle_mm": np.median(dp[:, k:]),
            "knot_deg": np.median(da[:, :k]), "handle_deg": np.median(da[:, k:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-run", type=Path, required=True)
    ap.add_argument("--timing-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--windows", default="data/robomimic/datasets/tool_hang/ph/windows_K3_c2.50_g5_rest_pilot.hdf5")
    ap.add_argument("--n", type=int, default=256, help="windows per set")
    ap.add_argument("--draws", type=int, default=8, help="Stage 1 samples per window")
    ap.add_argument("--nfe", type=int, default=10)
    args = ap.parse_args()

    for r in args.timing_runs:
        if (r / "stats.json").read_text() != (args.pose_run / "stats.json").read_text():
            raise SystemExit(f"{r} has a different stats.json from the pose run")
    stats, val = wl.load_stats(args.pose_run / "stats.json", cls=ts.Stats)
    w = wl.load_windows(args.windows)
    tr_idx, va_idx = wl.split(w, val)
    pose_model = PoseRFM(nnx.Rngs(params=0, dropout=0), dropout=0.0)
    load_params(pose_model, latest(args.pose_run))
    pose_model.eval()
    timing = {}
    for r in args.timing_runs:
        m = TimingGripperNet(nnx.Rngs(params=0, dropout=0), dropout=0.0)
        load_params(m, latest(r))
        m.eval()
        timing[r.name] = m

    sample = jax.jit(lambda m, key, c: ts.sample(m, ts.sample_prior(key, c.q0_pos, c.q0_rot, stats), c, stats,
                                                 args.nfe))
    predict = jax.jit(lambda m, x, c: ts.predict_timing(m, x, c, stats))
    rng = np.random.default_rng(0)
    for name, idx in (("train", tr_idx), ("val", va_idx)):
        rows = rng.choice(idx, min(args.n, len(idx)), replace=False)
        sub = {k: v[rows] for k, v in w.items()}
        cond, gt, tg = ts.make_cond(sub, stats), ts.target_poses(sub), ts.target_timing(sub)
        h_gt = np.exp(np.asarray(tg.log_h))
        xs = [sample(pose_model, jax.random.PRNGKey(d), cond) for d in range(args.draws)]
        gaps = [pose_gap(x, gt) for x in xs]
        print(f"\n[{name}] {len(rows)} windows, {args.draws} Stage 1 draws; Stage 1 gap to ground truth (median): "
              + " ".join(f"{k} {np.mean([g[k] for g in gaps]):.2f}" for k in gaps[0]))
        print(f"{'model':24s} {'GT h_err':>9s} {'S1 h_err':>9s} {'S1 log h spread':>16s} {'GT grip':>8s} "
              f"{'S1 grip':>8s}")
        for mname, m in timing.items():
            h, g = (np.asarray(a) for a in predict(m, gt, cond))
            err_gt = np.median(np.abs(h / h_gt - 1))
            acc_gt = np.mean((g > 0) == (np.asarray(tg.grip) > 0.5))
            hs, accs = [], []
            for x in xs:
                h, g = (np.asarray(a) for a in predict(m, x, cond))
                hs.append(h)
                accs.append(np.mean((g > 0) == (np.asarray(tg.grip) > 0.5)))
            hs = np.stack(hs)
            err_s1 = np.median(np.abs(hs / h_gt - 1))
            # Spread between Stage 1 draws of the same window: std of log h, median over windows and segments.
            spread = np.median(np.log(hs).std(0))
            print(f"{mname:24s} {err_gt:9.3f} {err_s1:9.3f} {spread:16.3f} {acc_gt:8.3f} {np.mean(accs):8.3f}")


if __name__ == "__main__":
    main()
