"""Fit tail-free K-segment S-fit Bézier windows (tau0 = 0) at every 20 Hz anchor of each Tool Hang demo, with partial windows
and a token valid mask near the demo end, one resumable file per demo (docs/tool_hang/local_tau0_notail_mask_plan.md)."""

import os

# Must be set before JAX/NumPy start. Small fits run faster on CPU, and 1 thread per worker prevents core oversubscription.
os.environ["JAX_PLATFORMS"] = "cpu"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import h5py
import jax
import numpy as np
from scipy.spatial.transform import Rotation

# The fits run in float64 (this was set before through the fit_local_windows import).
jax.config.update("jax_enable_x64", True)

from bezier_rfm.fitting import CONTROL_DT  # noqa: E402
from bezier_rfm.fitting.gripper import ramp  # noqa: E402
from bezier_rfm.fitting.local_windows import (GRIP_REG, MAX_STEPS, decode_notail, fit_window_notail,  # noqa: E402
                                              load_demo_notail, window_errors)

GRIP_WARN = 5.0  # |grip| above this flags an ill-conditioned gripper fit


def demo_job(job):
    """Fit every kept window of one demo and write <out-dir>/<demo>.hdf5 atomically.

    Args:
        job (tuple): Output path, actions path, start path, demo name, c, k, m, h_min, reg_weight, grip_sigma, grip_reg.

    Returns:
        str: Summary line.
    """
    out, actions_path, start_path, name, c, k, m, h_min, reg_weight, sigma, grip_reg = job
    start = time.perf_counter()
    full, s, n_real = load_demo_notail(actions_path, start_path, name, c, h_min)
    t_all = CONTROL_DT * np.arange(len(full))
    p_all, r_all = full[:, :3], Rotation.from_rotvec(full[:, 3:6]).as_matrix()
    g_ramp = ramp(full[1:, 6], t_all[1:], sigma)

    # Anchors 0 .. L - 2 with at least one full clock unit left; s never decreases, so they form a prefix.
    k_full = np.floor(s[-1] - s[:n_real - 1] + 1e-9).astype(int)
    t_idx = np.flatnonzero(k_full >= 1)
    k_valid = np.minimum(k, k_full[t_idx]).astype(np.int32)
    windows = [fit_window_notail(i, kv, t_all, s, p_all, r_all, g_ramp, k, reg_weight, grip_reg) for i, kv in zip(t_idx, k_valid)]
    pos, rot, grip, tau, h, valid_mask = (np.stack([w[i] for w in windows]) for i in range(6))
    diags = [w[6] for w in windows]

    *dec, n_plan = decode_notail(pos, rot, grip, tau, k_valid, m)
    pos_err, rot_err, agree, valid = window_errors(dec, n_plan, full, n_real)
    h8 = valid & (np.arange(1, MAX_STEPS + 1)[None] <= 8)
    rms = lambda x, mask: float(np.sqrt(np.mean(x[mask] ** 2)))
    win_pos = np.sqrt((pos_err**2 * valid).sum(1) / valid.sum(1))
    grip_max = float(np.abs(grip[valid_mask]).max())
    stats = {
        "pos_rms_exec_mm": 1000 * rms(pos_err, valid), "rot_rms_exec_deg": np.degrees(rms(rot_err, valid)),
        "grip_agree_exec": float(agree[valid].mean()),
        "pos_rms_h8_mm": 1000 * rms(pos_err, h8), "rot_rms_h8_deg": np.degrees(rms(rot_err, h8)),
        "grip_agree_h8": float(agree[h8].mean()),
    }
    seconds = time.perf_counter() - start

    temporary = out.with_name(out.name + ".tmp")
    with h5py.File(temporary, "w") as f:
        for key, value in (("pos", pos), ("rot", rot), ("grip", grip), ("tau", tau), ("h", h), ("valid_mask", valid_mask),
                           ("k_valid", k_valid), ("t_idx", t_idx.astype(np.int32))):
            f.create_dataset(key, data=value)
        f.create_dataset("fit_cost", data=np.array([d["cost"] for d in diags]))
        f.create_dataset("fit_status", data=np.array([d["status"] for d in diags], np.int32))
        f.create_dataset("fit_charts", data=np.array([d["charts"] for d in diags], np.int32))
        f.create_dataset("win_pos_rms_mm", data=1000 * win_pos)
        f.attrs.update({"demo": name, "c": c, "h_min": h_min, "k": k, "m": m, "t_p": 2 * k + 2, "reg_weight": reg_weight,
                        "grip_sigma": sigma, "grip_reg": grip_reg, "grip_max_abs": grip_max, "n_real": n_real,
                        "no_tail": True, "n_brake": 0, "n_hold": 0, "n_dropped": n_real - 1 - len(t_idx),
                        "seconds": seconds, **stats})
    os.replace(temporary, out)
    # Each (k_valid, row count) shape compiles new code with ~30k memory maps per demo; free it before the next demo,
    # or a worker passes the default vm.max_map_count (65530) and LLVM fails to allocate.
    jax.clear_caches()
    warn = f" WARNING max |grip| > {GRIP_WARN}" if grip_max > GRIP_WARN else ""
    return (f"{name}: {len(t_idx)} windows ({n_real - 1 - len(t_idx)} dropped, k_valid counts "
            f"{np.bincount(k_valid, minlength=k + 1)[1:].tolist()}), exec pos {stats['pos_rms_exec_mm']:.2f} mm / "
            f"rot {stats['rot_rms_exec_deg']:.3f} deg / grip {100 * stats['grip_agree_exec']:.2f}%, "
            f"worst window {1000 * win_pos.max():.2f} mm, min h {h[h > 0].min():.4f} s, max |grip| {grip_max:.2f} "
            f"({seconds:.0f} s){warn}")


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
                                                      "h_min": float(f.attrs["h_min"]), "tail": False})
        for path in files:
            with h5py.File(path, "r") as f:
                pos, rot, grip, tau, k_valid = (f[key][()] for key in ("pos", "rot", "grip", "tau", "k_valid"))
                n_real = int(f.attrs["n_real"])
                if int(f.attrs["m"]) != m:
                    raise ValueError(f"{path.name}: m = {f.attrs['m']}, expected {m}")
            p_hat, r_hat, g_hat, n_plan = decode_notail(pos, rot, grip, tau, k_valid, m)
            last = len(pos) - 1
            # Output row i is the decoded pose at t = 0.05 (i + 1), the target of raw action i.
            idx = np.zeros((n_real, 2), int)
            i, held = 0, 0
            while i < n_real:
                if i <= last:
                    n = min(int(n_plan[i]), n_real - i)
                    idx[i:i + n] = np.stack([np.full(n, i), np.arange(n)], 1)
                    i += n
                else:
                    # Past the last anchor: run window N - 1 to its last executed tick, then hold that tick.
                    j = i - last
                    if j >= n_plan[last]:
                        j, held = int(n_plan[last]) - 1, held + 1
                    idx[i] = (last, j)
                    i += 1
            w, j = idx[:, 0], idx[:, 1]
            actions = np.concatenate([p_hat[w, j], Rotation.from_matrix(r_hat[w, j]).as_rotvec(),
                                      np.where(g_hat[w, j] > 0.0, 1.0, -1.0)[:, None]], axis=1)
            group = data.create_group(path.stem)
            group.create_dataset("actions", data=actions)
            group.attrs["n_calls"] = len(np.unique(w))
            print(f"{path.stem}: {n_real} actions from {len(np.unique(w))} windows, {held} held", flush=True)
    os.replace(temporary, out)
    print(f"Wrote {out}")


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
    parser.add_argument("--c", type=float, default=1.5)
    parser.add_argument("--k", type=int, default=4, help="Segments per window")
    parser.add_argument("--m", type=int, default=3, help="Executed segments per window, 1 <= m < k")
    parser.add_argument("--h-min", type=float, default=0.10)
    parser.add_argument("--reg-weight", type=float, default=1e-6)
    parser.add_argument("--grip-sigma", type=float, default=0.05)
    parser.add_argument("--grip-reg", type=float, default=GRIP_REG, help="Ridge weight per gripper control")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--demos", nargs="+", default=["demo_0", "demo_17"], help='Demonstration names, or "all"')
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pack-chained", type=Path, help="Pack chained executed actions of all files in --out-dir into this file and exit")
    args = parser.parse_args()
    if not 1 <= args.m < args.k:
        parser.error("need 1 <= --m < --k: full windows drop H1[K], so segment K - 1 does not decode exactly")
    if args.pack_chained is not None:
        pack_chained(args.out_dir, args.actions, args.pack_chained, args.m)
        return
    if args.demos == ["all"]:
        with h5py.File(args.actions, "r") as f:
            args.demos = sorted(f["data"].keys(), key=lambda key: int(key.split("_")[1]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.out_dir / f"{name}.hdf5", str(args.actions), str(args.rest_start), name, args.c, args.k, args.m,
             args.h_min, args.reg_weight, args.grip_sigma, args.grip_reg) for name in args.demos]
    total = len(jobs)
    jobs = [job for job in jobs if not job[0].exists()]
    print(f"{len(jobs)} demos to fit ({total - len(jobs)} already exist, {total} total)", flush=True)
    t_all = time.perf_counter()
    # JAX is not fork-safe once started, so the workers are spawned.
    with get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for done, line in enumerate(pool.imap_unordered(demo_job, jobs), 1):
            elapsed = time.perf_counter() - t_all
            eta = elapsed * (len(jobs) - done) / done
            print(f"[{done}/{len(jobs)}] {line} | elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
