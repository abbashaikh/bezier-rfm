"""Fit the uniform-clock Bézier baseline data (H55): rest-start R^3 x SO(3) fits with fixed h-second segments on shifted
20 Hz grids, a brake-and-hold tail, and the 1D tanh-ramp gripper channel. One resumable file <demo>_g<i>.hdf5 per fit.

Run from the repo root (the H55 data bezier_u015_reg1e-6_k5):
    uv run python baselines/scripts/fit_uniform_bezier.py --out-dir data/robomimic/datasets/tool_hang/ph/bezier_u015_reg1e-6_k5 --demos all
"""

import os

# Must be set before JAX/NumPy start. Small fits run faster on CPU, and 1 thread per worker prevents core oversubscription.
os.environ["JAX_PLATFORMS"] = "cpu"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

jax.config.update("jax_enable_x64", True)

from bezier_rfm.fitting import CONTROL_DT  # noqa: E402
from bezier_rfm.fitting.bezier import decode  # noqa: E402
from bezier_rfm.fitting.fit import fit, initialize  # noqa: E402
from bezier_rfm.fitting.gripper import design, fit_grip_controls, ramp  # noqa: E402
from bezier_rfm.fitting.tail import brake_and_hold  # noqa: E402


def uniform_grid(n, h, offset):
    """Return uniform segment durations, start time, and terminal padding steps on the 20 Hz grid.

    Args:
        n (int): Number of action rows including the start pose.
        h (float): Segment duration in s, a multiple of CONTROL_DT.
        offset (float): Grid offset in segments, in [0, 1).

    Returns:
        tuple: Segment durations (K,), start time t0 (s), and terminal padding steps n_pad.
    """
    stride = int(round(h / CONTROL_DT))
    if abs(stride * CONTROL_DT - h) > 1e-9 or stride < 1:
        raise ValueError(f"h={h} must be a positive multiple of {CONTROL_DT}")
    start_step = int(round(offset * stride))
    n_pad = (-(n - 1 - start_step)) % stride
    k = (n - 1 + n_pad - start_step) // stride
    return np.full(k, stride * CONTROL_DT), start_step * CONTROL_DT, n_pad


def tail_actions(actions, h, k, grids):
    """Append the brake-and-hold tail with the shortest hold that leaves k knots at or after the last raw action on every grid.

    Args:
        actions (np.ndarray): Rest-start actions, row i at t = 0.05 i, shape (N + 1, 7).
        h (float): Segment duration, s.
        k (int): Segments per window K.
        grids (int): Number of shifted grids.

    Returns:
        tuple: Augmented actions, shape (N + 1 + n_brake + n_hold, 7), and the brake_and_hold info dict.
    """
    t_end = CONTROL_DT * (len(actions) - 1)
    n_hold = 3 * k
    while True:
        aug, info = brake_and_hold(actions, n_hold)
        grid = (uniform_grid(len(aug), h, g / grids) for g in range(grids))
        if all(np.sum(t0 + np.cumsum(hk) >= t_end - 1e-9) >= k for hk, t0, _ in grid):
            return aug, info
        n_hold += 3


def inter_sample(ctrl, h, t, p, r):
    """Measure the decoded curve between 20 Hz commands: midpoint deviation and 40 Hz acceleration.

    Args:
        ctrl (Controls): Fitted controls.
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Command times relative to knot 0, spaced CONTROL_DT, shape (M,).
        p (np.ndarray): Commanded positions, shape (M, 3).
        r (np.ndarray): Commanded rotations, shape (M, 3, 3).

    Returns:
        dict: Max and p95 midpoint deviation (m, rad) and 40 Hz acceleration (m/s^2, rad/s^2).
    """
    dt = CONTROL_DT / 2
    # 40 Hz grid: even rows are the command times, odd rows the half-steps between them.
    p_hat, r_hat = (np.asarray(a) for a in decode(ctrl, h, t[0] + dt * np.arange(2 * len(t) - 1)))
    mid_p = 0.5 * (p[:-1] + p[1:])
    mid_r = Rotation.from_matrix(r[:-1]) * Rotation.from_rotvec(0.5 * Rotation.from_matrix(np.swapaxes(r[:-1], 1, 2) @ r[1:]).as_rotvec())
    mid_pos = np.linalg.norm(p_hat[1::2] - mid_p, axis=1)
    mid_rot = (Rotation.from_matrix(r_hat[1::2]).inv() * mid_r).magnitude()
    acc_lin = np.linalg.norm(np.diff(p_hat, 2, axis=0), axis=1) / dt**2
    legs = Rotation.from_matrix(np.swapaxes(r_hat[:-1], 1, 2) @ r_hat[1:]).as_rotvec()
    acc_ang = np.linalg.norm(np.diff(legs, axis=0), axis=1) / dt**2
    out = {}
    for key, x in (("mid_pos_m", mid_pos), ("mid_rot_rad", mid_rot), ("acc_lin_mps2", acc_lin), ("acc_ang_radps2", acc_ang)):
        out[f"{key}_max"], out[f"{key}_p95"] = float(np.max(x)), float(np.percentile(x, 95))
    return out


def fit_job(job):
    """Fit one demo on one grid, add the gripper channel, and write it to its own file.

    Args:
        job (tuple): Output path, actions path, start-pose path, demo name, h, grid offset, K, number of grids,
            reg_weight, gripper sigma.

    Returns:
        str: Summary line.
    """
    out, path, start_path, name, h_seg, offset, k, grids, reg_weight, sigma = job
    with h5py.File(path, "r") as f:
        actions = f[f"data/{name}/actions"][:]
    # Rest start: q_0 = eef[0] at t = 0 and actions[i] at t = 0.05 (i + 1). Row 0 is the pose only; it is never sent.
    with h5py.File(start_path, "r") as f:
        start = f[f"data/{name}/actions"][0]
    actions = np.concatenate([start[None], actions])
    n_real = len(actions) - 1
    actions, tail_info = tail_actions(actions, h_seg, k, grids)
    h, t0, n_pad = uniform_grid(len(actions), h_seg, offset)
    if n_pad:
        actions = np.concatenate([actions, np.repeat(actions[-1:], n_pad, axis=0)])
    n = len(actions)
    p, r = actions[:, :3], Rotation.from_rotvec(actions[:, 3:6]).as_matrix()
    t_fit = time.perf_counter()
    c0 = initialize(p, r, [], h, (len(h),), t0)
    t = CONTROL_DT * np.arange(n)
    # Fit targets are the commands strictly inside (t0, t_end), in time relative to knot 0.
    first = int(np.floor(t0 / CONTROL_DT + 1e-9)) + 1
    # H_0 = q_0 on the unshifted grid, so the fitted spline starts with zero velocity; shifted grids keep H_0 free.
    fix_h0 = bool(t0 == 0)
    ctrl, diag = fit(c0, h, t[first:-1] - t0, p[first:-1], r[first:-1], n - first + 1, fix_h0=fix_h0, reg_weight=reg_weight)
    # Decoded on the covered raw commands only, so a replay sends the same commands as without the tail.
    covered = slice(first, n_real + 1)
    p_hat, r_hat = (np.asarray(a) for a in decode(ctrl, h, t[covered] - t0))
    decoded = np.concatenate([p_hat, Rotation.from_matrix(r_hat).as_rotvec(), actions[covered, 6:7]], axis=1)
    pos_err = np.linalg.norm(p_hat - p[covered], axis=1)
    rot_err = Rotation.from_matrix(np.swapaxes(r_hat, 1, 2) @ r[covered]).magnitude()
    diag.update({
        "seconds": time.perf_counter() - t_fit,
        "pos_rms_m": float(np.sqrt(np.mean(pos_err**2))),
        "rot_rms_rad": float(np.sqrt(np.mean(rot_err**2))),
        "t0": float(t0),
        "first_action": first,
        "rest_start": True,
        "fix_h0": fix_h0,
        "reg_weight": reg_weight,
        **inter_sample(ctrl, h, t[covered] - t0, p[covered], r[covered]),
    })
    # Fit error on the brake and hold rows inside the fit range (the last row is the fixed end knot).
    rows = slice(max(first, n_real + 1), n - 1)
    tp, tr = (np.asarray(a) for a in decode(ctrl, h, t[rows] - t0))
    diag.update({
        "tail_pos_rms_m": float(np.sqrt(np.mean(np.sum((tp - p[rows]) ** 2, axis=1)))),
        "tail_rot_rms_rad": float(np.sqrt(np.mean(Rotation.from_matrix(np.swapaxes(tr, 1, 2) @ r[rows]).magnitude() ** 2))),
        "t_b": tail_info["t_b"], "n_brake": tail_info["n_brake"], "n_hold": tail_info["n_hold"],
    })
    # Gripper channel on the same knots: rows from 1 (row 0 is the start pose) inside the spline, tail rows included.
    command = actions[:, 6]
    grip_rows = np.flatnonzero((np.arange(n) >= 1) & (t - t0 >= 0.0) & (t - t0 <= h.sum() + 1e-9))
    tg = t[grip_rows] - t0
    k1 = len(h) + 1
    g, big_g = fit_grip_controls(h, tg, ramp(command[grip_rows], tg, sigma), fix_h0, np.zeros(2 * k1), 0.0)
    real = grip_rows[grip_rows <= n_real]
    mismatch = int(np.sum(np.where(design(h, t[real] - t0) @ np.r_[g, big_g] > 0.0, 1.0, -1.0) != command[real]))
    jax.clear_caches()  # each demo has a distinct (N, K) shape; free its compiled executables so worker RAM stays flat

    temporary = out.with_name(out.name + ".tmp")
    with h5py.File(temporary, "w") as f:
        for key, value in zip(("q_pos", "q_rot", "H_pos", "H_rot"), ctrl):
            f.create_dataset(key, data=value)
        f.create_dataset("h", data=h)
        f.create_dataset("actions", data=decoded)
        f.create_dataset("targets", data=actions)
        f.create_dataset("grip_g", data=g)
        f.create_dataset("grip_G", data=big_g)
        f.attrs.update({"demo": name, "offset": offset, "h_min": h_seg, "t0": diag["t0"], "first_action": first,
                        "fix_h0": fix_h0, "rest_start": True, "reg_weight": reg_weight, "diagnostics": json.dumps(diag),
                        "n_real": n_real, "t_end_real": CONTROL_DT * n_real, "t_b": tail_info["t_b"],
                        "n_brake": tail_info["n_brake"], "n_hold": tail_info["n_hold"], "v_end": tail_info["v_end"],
                        "grip_sigma": float(sigma), "grip_target": "tanh"})
    os.replace(temporary, out)
    return (f"{out.name}: K {len(h)}, t0 {t0:.3f} s, status {diag['status']}, pos RMS {1000 * diag['pos_rms_m']:.2f} mm, "
            f"rot RMS {1000 * diag['rot_rms_rad']:.2f} mrad, gripper mismatches {mismatch} ({diag['seconds']:.0f} s)")


def main():
    """Fit all demos on all grids in parallel; existing files are skipped.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="One file <demo>_g<i>.hdf5 per fit")
    parser.add_argument("--actions", type=Path, default=root / "low_dim_abs.hdf5", help="Raw absolute actions")
    parser.add_argument("--rest-start", type=Path, default=root / "low_dim_abs_q0start.hdf5",
                        help="Start pose file: actions[0, :6] is the grip-site pose at state 0")
    parser.add_argument("--demos", nargs="+", default=["demo_0"], help='Demonstration names, or "all"')
    parser.add_argument("--h", type=float, default=0.15, help="Segment duration, s (a multiple of 0.05)")
    parser.add_argument("--grids", type=int, default=3, help="Shifted grids, offsets i / grids")
    parser.add_argument("--k", type=int, default=5, help="Segments per window K (sets the tail length)")
    parser.add_argument("--reg-weight", type=float, default=1e-6, help="Weight of the endpoint-acceleration penalty")
    parser.add_argument("--grip-sigma", type=float, default=0.05, help="Tanh ramp time scale of the gripper target, s")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.demos == ["all"]:
        with h5py.File(args.actions, "r") as f:
            args.demos = sorted(f["data"].keys(), key=lambda key: int(key.split("_")[1]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.out_dir / f"{name}_g{i}.hdf5", str(args.actions), str(args.rest_start), name, args.h, i / args.grids,
             args.k, args.grids, args.reg_weight, args.grip_sigma) for name in args.demos for i in range(args.grids)]
    total = len(jobs)
    jobs = [job for job in jobs if not job[0].exists()]
    print(f"{len(jobs)} fits to run ({total - len(jobs)} already exist, {total} total)", flush=True)
    t_all = time.perf_counter()
    # JAX is not fork-safe once started, so the workers are spawned; recycling workers returns XLA arenas to the OS.
    with get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool:
        for done, line in enumerate(pool.imap_unordered(fit_job, jobs), 1):
            elapsed = time.perf_counter() - t_all
            print(f"[{done}/{len(jobs)}] {line} | elapsed {elapsed / 60:.1f} min, "
                  f"ETA {elapsed * (len(jobs) - done) / done / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
