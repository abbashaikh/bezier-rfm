"""Fit Tool Hang demos with official B-spline Policy (ScipyBSplineCompression) across max_error tolerances."""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import generate_knots, make_lsq_spline
from scipy.spatial.transform import Rotation

CONTROL_DT = 0.05


def rotvec_to_rot6d(rotvec):
    """Convert axis-angle vectors to 6D rotations (first two rows of R).

    Args:
        rotvec (np.ndarray): Rotation vectors, shape (N, 3).

    Returns:
        np.ndarray: 6D rotation representation, shape (N, 6).
    """
    return Rotation.from_rotvec(rotvec).as_matrix()[:, :2, :].reshape(-1, 6)


def rot6d_to_matrix(rot6d):
    """Project 6D rotations to SO(3) matrices by Gram-Schmidt on the two rows.

    Args:
        rot6d (np.ndarray): 6D rotations, shape (N, 6).

    Returns:
        np.ndarray: Rotation matrices, shape (N, 3, 3).
    """
    a1 = rot6d[:, :3]
    a2 = rot6d[:, 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def compress_multi_eps(data, eps_list, s=1e-12):
    """Run one FITPACK generate_knots pass and capture the first fit meeting each max_error threshold.

    Args:
        data (np.ndarray): Action trajectory to fit, shape (N, D).
        eps_list (list): Target max_error thresholds (sorted descending).
        s (float): FITPACK smoothing parameter passed to generate_knots.

    Returns:
        dict: Mapping from eps (float) to (knots, ctrl, pred, max_err, converged).
    """
    t = np.arange(len(data), dtype=np.float64)
    hits = {}
    last = None
    for knots in generate_knots(t, data, s=s):
        spl = make_lsq_spline(t, data, knots, k=3)
        pred = spl(t)
        err = float(np.abs(pred - data).max())
        last = (knots.copy(), spl.c.copy(), pred, err)
        for eps in eps_list:
            if eps not in hits and err < eps:
                hits[eps] = (*last, True)
        if len(hits) == len(eps_list):
            break
    for eps in eps_list:
        if eps not in hits:
            hits[eps] = (*last, False)
    return hits


def fit_demo_job(job):
    """Fit one demo for all requested variants and tolerances.

    Args:
        job (tuple): Actions HDF5 path, demo name, variants list, eps list (descending), FITPACK s.

    Returns:
        tuple: Demo name and nested dict variant -> eps -> fit result dict.
    """
    actions_path, name, variants, eps_list, s = job
    with h5py.File(actions_path, "r") as f:
        actions = f[f"data/{name}/actions"][:].astype(np.float64)
    p_true = actions[:, :3]
    r_true = Rotation.from_rotvec(actions[:, 3:6]).as_matrix()
    r6 = r_true[:, :2, :].reshape(-1, 6)
    grip_true = actions[:, 6:7]
    duration = CONTROL_DT * (len(actions) - 1)

    out = {}
    for variant in variants:
        data = np.hstack([p_true, r6, grip_true]) if variant == "10d" else np.hstack([p_true, r6])
        t0 = time.perf_counter()
        hits = compress_multi_eps(data, eps_list, s=s)
        elapsed = time.perf_counter() - t0
        out[variant] = {}
        for eps in eps_list:
            knots, ctrl, pred, max_err, converged = hits[eps]
            p_hat = pred[:, :3]
            r_hat = rot6d_to_matrix(pred[:, 3:9])
            grip_hat = np.clip(pred[:, 9:10], -1.0, 1.0) if variant == "10d" else grip_true
            decoded = np.concatenate([p_hat, Rotation.from_matrix(r_hat).as_rotvec(), grip_hat], axis=1)

            pos_err = np.linalg.norm(p_hat - p_true, axis=1)
            rot_err = Rotation.from_matrix(np.swapaxes(r_hat, 1, 2) @ r_true).magnitude()
            unique_knots = knots[3:-3]
            k_seg = len(unique_knots) - 1
            n_ctrl = len(ctrl)
            out[variant][eps] = {
                "actions": decoded,
                "knots": knots,
                "ctrl": ctrl,
                "diag": {
                    "n_steps": int(len(actions)),
                    "duration_s": float(duration),
                    "k_seg": int(k_seg),
                    "n_ctrl": int(n_ctrl),
                    "seg_per_s": float(k_seg / duration),
                    "pose_time_scalars": int(9 * n_ctrl + (k_seg + 1)),
                    "total_scalars": int((10 if variant == "10d" else 9) * n_ctrl + (k_seg + 1)),
                    "pose_time_scalars_per_s": float((9 * n_ctrl + (k_seg + 1)) / duration),
                    "total_scalars_per_s": float(((10 if variant == "10d" else 9) * n_ctrl + (k_seg + 1)) / duration),
                    "max_err": float(max_err),
                    "converged": bool(converged),
                    "pos_rms_m": float(np.sqrt(np.mean(pos_err**2))),
                    "rot_rms_rad": float(np.sqrt(np.mean(rot_err**2))),
                    "seconds": float(elapsed),
                },
            }
    return name, out


def check_rot6d_roundtrip(actions_path):
    """Verify rotvec -> rot6d -> matrix -> rotvec round-trip on demo_0.

    Args:
        actions_path (Path): Path to low_dim_abs.hdf5.

    Returns:
        float: Maximum geodesic round-trip error in radians.
    """
    with h5py.File(actions_path, "r") as f:
        rv = f["data/demo_0/actions"][:, 3:6].astype(np.float64)
    r_true = Rotation.from_rotvec(rv).as_matrix()
    r_rec = rot6d_to_matrix(rotvec_to_rot6d(rv))
    err = float(Rotation.from_matrix(np.swapaxes(r_rec, 1, 2) @ r_true).magnitude().max())
    if err > 1e-12:
        raise RuntimeError(f"rot6d round-trip error too large: {err:.3e} rad")
    return err


def main():
    """Fit all demos with BSP-10D and BSP-9D across tolerances and save HDF5 files and summary JSON.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, default=root / "low_dim_abs.hdf5")
    parser.add_argument("--variants", nargs="+", default=["10d", "9d"], choices=["10d", "9d"])
    parser.add_argument("--eps", type=float, nargs="+", default=[0.10, 0.08, 0.05, 0.03, 0.02, 0.015, 0.01, 0.005, 0.002])
    parser.add_argument("--s", type=float, default=1e-12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=root / "bsp_fits")
    parser.add_argument("--summary", type=Path, default=Path("docs/tool_hang/exp1_bsp/bsp_fits_summary.json"))
    args = parser.parse_args()

    rt_err = check_rot6d_roundtrip(args.actions)
    print(f"rot6d round-trip check passed: max {rt_err:.2e} rad")

    eps_list = sorted({float(e) for e in args.eps}, reverse=True)
    with h5py.File(args.actions, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        env_args = f["data"].attrs["env_args"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    jobs = [(str(args.actions), name, args.variants, eps_list, args.s) for name in demos]
    t_all = time.perf_counter()
    results = {}
    with Pool(args.workers) as pool:
        for i, (name, res) in enumerate(pool.imap_unordered(fit_demo_job, jobs), 1):
            results[name] = res
            if i % 40 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] elapsed {time.perf_counter() - t_all:.1f} s", flush=True)

    summary = {"settings": {"actions": str(args.actions), "variants": args.variants, "eps": eps_list, "s": args.s}, "fits": {}}
    for variant in args.variants:
        summary["fits"][variant] = {}
        for eps in eps_list:
            tag = f"{eps:g}"
            out_path = args.out_dir / f"bsp_{variant}_eps{tag}.hdf5"
            tmp_path = out_path.with_name(out_path.name + ".tmp")
            diags = {}
            with h5py.File(tmp_path, "w") as g:
                data_grp = g.create_group("data")
                data_grp.attrs["env_args"] = env_args
                data_grp.attrs["bsp"] = json.dumps({"variant": variant, "max_error": eps, "s": args.s, "degree": 3})
                for name in demos:
                    item = results[name][variant][eps]
                    grp = data_grp.create_group(name)
                    grp.create_dataset("actions", data=item["actions"])
                    bsp = grp.create_group("bsp")
                    bsp.create_dataset("knots", data=item["knots"])
                    bsp.create_dataset("ctrl", data=item["ctrl"])
                    bsp.attrs["diagnostics"] = json.dumps(item["diag"])
                    diags[name] = item["diag"]
            os.replace(tmp_path, out_path)
            summary["fits"][variant][tag] = {
                "path": str(out_path),
                "demos": diags,
            }
            seg_rates = [d["seg_per_s"] for d in diags.values()]
            pt_rates = [d["pose_time_scalars_per_s"] for d in diags.values()]
            tot_rates = [d["total_scalars_per_s"] for d in diags.values()]
            pos_rms = [1000.0 * d["pos_rms_m"] for d in diags.values()]
            rot_rms = [np.degrees(d["rot_rms_rad"]) for d in diags.values()]
            conv = sum(d["converged"] for d in diags.values())
            print(
                f"BSP-{variant.upper()} eps={tag:<5} | conv {conv}/200 | "
                f"seg/s med {np.median(seg_rates):.2f} (mean {np.mean(seg_rates):.2f}) | "
                f"pose+t scal/s med {np.median(pt_rates):.1f} (tot {np.median(tot_rates):.1f}) | "
                f"RMS {np.median(pos_rms):.2f} mm, {np.median(rot_rms):.2f} deg"
            )

    args.summary.write_text(json.dumps(summary, indent=1))
    print(f"Wrote summary to {args.summary}")


if __name__ == "__main__":
    main()
