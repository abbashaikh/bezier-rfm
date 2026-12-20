"""Fit a fresh K-segment S-fit Bézier window (tau0 = 0) at every 20 Hz anchor of each Tool Hang demo, one resumable file per demo
(docs/tool_hang/local_tau0_fit_plan.md)."""

import os

# Must be set before JAX/NumPy start. Small fits run faster on CPU, and 1 thread per worker prevents core oversubscription.
os.environ["JAX_PLATFORMS"] = "cpu"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse
import json
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import h5py
import jax
import numpy as np
from scipy.spatial.transform import Rotation

jax.config.update("jax_enable_x64", True)

from bezier_rfm.fitting import CONTROL_DT  # noqa: E402
from bezier_rfm.fitting.gripper import ramp  # noqa: E402
from bezier_rfm.fitting.local_windows import (GRIP_REG, MAX_STEPS, decode_windows, fit_grip, fit_window, load_demo,  # noqa: E402
                                              window_errors)


def demo_job(job):
    """Fit every window of one demo and write <out-dir>/<demo>.hdf5 atomically.

    Args:
        job (tuple): Output path, actions path, start path, demo name, c, k, m, h_min, reg_weight, grip_sigma, grip_reg.

    Returns:
        str: Summary line.
    """
    out, actions_path, start_path, name, c, k, m, h_min, reg_weight, sigma, grip_reg = job
    start = time.perf_counter()
    aug, s_aug, n_real, info = load_demo(actions_path, start_path, name, c, k, h_min)
    t_aug = CONTROL_DT * np.arange(len(aug))
    p_aug, r_aug = aug[:, :3], Rotation.from_rotvec(aug[:, 3:6]).as_matrix()
    g_ramp = ramp(aug[1:, 6], t_aug[1:], sigma)

    windows = [fit_window(t_idx, t_aug, s_aug, p_aug, r_aug, g_ramp, k, reg_weight, grip_reg) for t_idx in range(n_real - 1)]
    pos, rot, grip, tau, h = (np.stack([w[i] for w in windows]) for i in range(5))
    diags = [w[5] for w in windows]

    *dec, n_plan = decode_windows(pos, rot, grip, tau, m)
    pos_err, rot_err, agree, valid = window_errors(dec, n_plan, aug, n_real)
    h8 = valid & (np.arange(1, MAX_STEPS + 1)[None] <= 8)
    rms = lambda x, mask: float(np.sqrt(np.mean(x[mask] ** 2)))
    win_pos = np.sqrt((pos_err**2 * valid).sum(1) / valid.sum(1))
    stats = {
        "pos_rms_exec_mm": 1000 * rms(pos_err, valid), "rot_rms_exec_deg": np.degrees(rms(rot_err, valid)),
        "grip_agree_exec": float(agree[valid].mean()),
        "pos_rms_h8_mm": 1000 * rms(pos_err, h8), "rot_rms_h8_deg": np.degrees(rms(rot_err, h8)),
        "grip_agree_h8": float(agree[h8].mean()),
    }
    seconds = time.perf_counter() - start

    temporary = out.with_name(out.name + ".tmp")
    with h5py.File(temporary, "w") as f:
        for key, value in (("pos", pos), ("rot", rot), ("grip", grip), ("tau", tau), ("h", h)):
            f.create_dataset(key, data=value)
        f.create_dataset("fit_cost", data=np.array([d["cost"] for d in diags]))
        f.create_dataset("fit_status", data=np.array([d["status"] for d in diags], np.int32))
        f.create_dataset("fit_charts", data=np.array([d["charts"] for d in diags], np.int32))
        f.create_dataset("win_pos_rms_mm", data=1000 * win_pos)
        f.attrs.update({"demo": name, "c": c, "h_min": h_min, "k": k, "m": m, "t_p": 2 * k + 2, "reg_weight": reg_weight,
                        "grip_sigma": sigma, "grip_reg": grip_reg, "grip_max_abs": np.abs(grip).max(), "n_real": n_real, "n_brake": info["n_brake"], "n_hold": info["n_hold"],
                        "seconds": seconds, **stats})
    os.replace(temporary, out)
    return (f"{name}: {n_real - 1} windows, exec pos {stats['pos_rms_exec_mm']:.2f} mm / rot {stats['rot_rms_exec_deg']:.3f} deg / "
            f"grip {100 * stats['grip_agree_exec']:.2f}%, h8 pos {stats['pos_rms_h8_mm']:.2f} mm / rot {stats['rot_rms_h8_deg']:.3f} deg / "
            f"grip {100 * stats['grip_agree_h8']:.2f}%, worst window {1000 * win_pos.max():.2f} mm, "
            f"min h {h.min():.4f} s, max |tau0| {np.abs(tau[:, 1]).max():.1e}, max |grip| {np.abs(grip).max():.2f} ({seconds:.0f} s)")


def refit_grip_job(job):
    """Refit only the gripper tokens of one existing demo file, keep its poses and times, and rewrite it atomically.

    Args:
        job (tuple): File path, actions path, start path, grip_reg.

    Returns:
        str: Summary line.
    """
    path, actions_path, start_path, grip_reg = job
    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
        pos, rot, tau, old = (f[key][()] for key in ("pos", "rot", "tau", "grip"))
    name, c, k, m, h_min, sigma = (attrs[key] for key in ("demo", "c", "k", "m", "h_min", "grip_sigma"))
    aug, _, n_real, _ = load_demo(actions_path, start_path, name, float(c), int(k), float(h_min))
    t_aug = CONTROL_DT * np.arange(len(aug))
    g_ramp = ramp(aug[1:, 6], t_aug[1:], float(sigma))
    grip = np.stack([fit_grip(t_idx, t_aug, tau[t_idx, 1::2], g_ramp, grip_reg) for t_idx in range(n_real - 1)])

    *dec, n_plan = decode_windows(pos, rot, grip, tau, int(m))
    _, _, agree, valid = window_errors(dec, n_plan, aug, n_real)
    h8 = valid & (np.arange(1, MAX_STEPS + 1)[None] <= 8)
    stats = {"grip_agree_exec": float(agree[valid].mean()), "grip_agree_h8": float(agree[h8].mean()),
             "grip_reg": grip_reg, "grip_max_abs": np.abs(grip).max()}

    temporary = path.with_name(path.name + ".tmp")
    shutil.copyfile(path, temporary)
    with h5py.File(temporary, "r+") as f:
        f["grip"][...] = grip
        f.attrs.update(stats)
    os.replace(temporary, path)
    return (f"{name}: grip exec {100 * stats['grip_agree_exec']:.2f}% / h8 {100 * stats['grip_agree_h8']:.2f}%, "
            f"max |grip| {np.abs(old).max():.2f} -> {stats['grip_max_abs']:.2f}")


def pack_chained(out_dir, actions_path, out, m):
    """Chain the executed chunks of every demo file into one (L, 7) action file for screen_replay.py.

    Args:
        out_dir (Path): Directory of <demo>.hdf5 window files.
        actions_path (Path): Raw absolute-action file, for env_args.
        out (Path): Output HDF5 path.
        m (int): Executed segments per window.

    Returns:
        None: Nothing.
    """
    files = sorted(out_dir.glob("demo_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
    with h5py.File(actions_path, "r") as f:
        env_args = f["data"].attrs["env_args"]
    temporary = out.with_name(out.name + ".tmp")
    with h5py.File(temporary, "w") as g:
        data = g.create_group("data")
        data.attrs["env_args"] = env_args
        with h5py.File(files[0], "r") as f:
            # Read by exp1_report.py to label the screen and compute the executed-chunk budget.
            data.attrs["local_windows"] = json.dumps({"c": float(f.attrs["c"]), "k": int(f.attrs["k"]), "m": m,
                                                      "h_min": float(f.attrs["h_min"]), "tail": True})
        for path in files:
            with h5py.File(path, "r") as f:
                pos, rot, grip, tau = (f[key][:] for key in ("pos", "rot", "grip", "tau"))
                n_real = int(f.attrs["n_real"])
                if int(f.attrs["m"]) != m:
                    raise ValueError(f"{path.name}: m = {f.attrs['m']}, expected {m}")
            p_hat, r_hat, g_hat, n_plan = decode_windows(pos, rot, grip, tau, m)
            # Output row i is the decoded pose at t = 0.05 (i + 1), the target of raw action i.
            idx = np.zeros((n_real, 2), int)
            i = 0
            while i < n_real:
                if i <= n_real - 2:
                    n = min(int(n_plan[i]), n_real - i)
                    idx[i:i + n] = np.stack([np.full(n, i), np.arange(n)], 1)
                    i += n
                else:
                    # No anchor starts at L - 1: tick 2 of window L - 2 lands on the last raw action.
                    idx[i] = (n_real - 2, 1)
                    i += 1
            w, j = idx[:, 0], idx[:, 1]
            actions = np.concatenate([p_hat[w, j], Rotation.from_matrix(r_hat[w, j]).as_rotvec(),
                                      np.where(g_hat[w, j] > 0.0, 1.0, -1.0)[:, None]], axis=1)
            group = data.create_group(path.stem)
            group.create_dataset("actions", data=actions)
            group.attrs["n_calls"] = len(np.unique(w))
            print(f"{path.stem}: {n_real} actions from {len(np.unique(w))} windows", flush=True)
    os.replace(temporary, out)
    print(f"Wrote {out}")


def refit_grip(args):
    """Refit the gripper tokens of every listed demo file whose grip_reg differs from --grip-reg, in parallel.

    Args:
        args (Namespace): Command-line arguments.

    Returns:
        None: Nothing.
    """
    paths = [args.out_dir / f"{name}.hdf5" for name in args.demos]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing files in {args.out_dir}: {missing[:5]} ...")
    todo = []
    for p in paths:
        with h5py.File(p, "r") as f:
            if f.attrs.get("grip_reg") != args.grip_reg:
                todo.append((p, str(args.actions), str(args.rest_start), args.grip_reg))
    print(f"{len(todo)} demos to refit ({len(paths) - len(todo)} already have grip_reg {args.grip_reg})", flush=True)
    t_all = time.perf_counter()
    with get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for done, line in enumerate(pool.imap_unordered(refit_grip_job, todo), 1):
            print(f"[{done}/{len(todo)}] {line} | elapsed {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


def main():
    """Fit all demos in parallel, one file per demo, or pack chained actions with --pack-chained.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, default=root / "low_dim_abs.hdf5")
    parser.add_argument("--rest-start", type=Path, default=root / "low_dim_abs_q0start.hdf5")
    parser.add_argument("--c", type=float, default=1.8)
    parser.add_argument("--k", type=int, default=3, help="Segments per window")
    parser.add_argument("--m", type=int, default=2, help="Executed segments per window, 1 <= m < k")
    parser.add_argument("--h-min", type=float, default=0.10)
    parser.add_argument("--reg-weight", type=float, default=1e-6)
    parser.add_argument("--grip-sigma", type=float, default=0.05)
    parser.add_argument("--grip-reg", type=float, default=GRIP_REG, help="Ridge weight per gripper control")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--demos", nargs="+", default=["demo_0", "demo_17"], help='Demonstration names, or "all"')
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pack-chained", type=Path, help="Pack chained executed actions of all files in --out-dir into this file and exit")
    parser.add_argument("--refit-grip", action="store_true",
                        help="Refit only the gripper tokens of the existing files in --out-dir with --grip-reg, and exit")
    args = parser.parse_args()
    if not 1 <= args.m < args.k:
        parser.error("need 1 <= --m < --k: the packed tokens drop H1[K], so segment K - 1 does not decode exactly")
    if args.pack_chained is not None:
        pack_chained(args.out_dir, args.actions, args.pack_chained, args.m)
        return
    if args.demos == ["all"]:
        with h5py.File(args.actions, "r") as f:
            args.demos = sorted(f["data"].keys(), key=lambda key: int(key.split("_")[1]))
    if args.refit_grip:
        refit_grip(args)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.out_dir / f"{name}.hdf5", str(args.actions), str(args.rest_start), name, args.c, args.k, args.m,
             args.h_min, args.reg_weight, args.grip_sigma, args.grip_reg) for name in args.demos]
    total = len(jobs)
    jobs = [job for job in jobs if not job[0].exists()]
    print(f"{len(jobs)} demos to fit ({total - len(jobs)} already exist, {total} total)", flush=True)
    t_all = time.perf_counter()
    # JAX is not fork-safe once started, so the workers are spawned; each worker keeps its compiled fit shapes for 20 demos.
    with get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for done, line in enumerate(pool.imap_unordered(demo_job, jobs), 1):
            elapsed = time.perf_counter() - t_all
            eta = elapsed * (len(jobs) - done) / done
            print(f"[{done}/{len(jobs)}] {line} | elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
