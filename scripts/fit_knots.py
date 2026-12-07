"""Fit Tool Hang demos with the H26 knot rules (S: segment clock, E: error-driven insertion), with S on shifted tick grids (H27),
or with S from a rest start (H34), optionally on shifted grids with a brake-and-hold tail before the fit (H36)."""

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

jax.config.update("jax_enable_x64", True)

from bezier_rfm.fitting.bezier import decode
from bezier_rfm.fitting.density import speed_weight
from bezier_rfm.fitting.fit import CONTROL_DT, fit, initialize
from bezier_rfm.fitting.knots import clock_h, error_knots, euclidean_proxy, grid_tau
from bezier_rfm.fitting.tail import brake_and_hold


def rule_h(actions, rule, c, h_min, lengths=None):
    """Return the segment durations of one knot rule; E gets the K of S.

    Args:
        actions (np.ndarray): q0-start absolute actions, shape (N, 7).
        rule (str): "S" or "E".
        c (float): Clock constant of S.
        h_min (float): Shortest segment, s.
        lengths (tuple | None): Lever lengths of speed_weight (m); None is linear speed only.

    Returns:
        np.ndarray: Segment durations h (s), shape (K,).
    """
    h = clock_h(speed_weight(actions, lengths=lengths), c, h_min)
    return h if rule == "S" else error_knots(euclidean_proxy(actions), len(h), h_min, allow_short=True)


def uniform_grid(n, h_min, offset=None):
    """Return uniform segment durations, start time, and terminal padding steps on the 20 Hz grid.

    Args:
        n (int): Number of action rows including start pose.
        h_min (float): Fixed segment duration in s, must be a multiple of CONTROL_DT.
        offset (float | None): Grid offset in segments, in [0, 1); None means 0.

    Returns:
        tuple: Segment durations h (K,), start time t0 (s), and terminal padding steps n_pad.
    """
    stride = int(round(h_min / CONTROL_DT))
    if abs(stride * CONTROL_DT - h_min) > 1e-9 or stride < 1:
        raise ValueError(f"uniform h_min={h_min} must be a positive multiple of {CONTROL_DT}")
    start_step = 0 if offset is None else int(round(offset * stride))
    n_pad = (-(n - 1 - start_step)) % stride
    k = (n - 1 + n_pad - start_step) // stride
    return np.full(k, stride * CONTROL_DT), start_step * CONTROL_DT, n_pad


def tail_actions(actions, rule, c, h_min, lengths, k, grids):
    """Append the brake-and-hold tail with the shortest hold that leaves k knots at or after the last raw action on every grid.

    Args:
        actions (np.ndarray): Rest-start actions, row i at t = 0.05 i, shape (N + 1, 7).
        rule (str): "S" or "U".
        c (float): Clock constant of S.
        h_min (float): Shortest segment (S) or fixed segment (U), s.
        lengths (tuple | None): Lever lengths of speed_weight (m).
        k (int): Segments per window K.
        grids (int): Number of shifted grids.

    Returns:
        tuple: Augmented actions, shape (N + 1 + n_brake + n_hold, 7), and the brake_and_hold info dict.
    """
    t_end = CONTROL_DT * (len(actions) - 1)
    # A hold tick is h_min long (the clock is clipped at rest), so 3 steps per tick is the first guess.
    n_hold = 3 * k
    while True:
        aug, info = brake_and_hold(actions, n_hold)
        if rule == "U":
            ok = all(np.sum(t0 + np.cumsum(h) >= t_end - 1e-9) >= k for h, t0, _ in (uniform_grid(len(aug), h_min, g / grids) for g in range(grids)))
        else:
            # The last window start before t_end needs k knots at or after t_end; all grids share one clock and one hold.
            w = speed_weight(aug, lengths=lengths)
            ok = all(np.sum(grid_tau(w, c, g / grids, h_min) >= t_end - 1e-9) >= k for g in range(grids))
        if ok:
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
    """Fit one demo with one rule (or one S grid) and decode it on the covered actions.

    Args:
        job (tuple): Actions path, demo name, rule, c, h_min, grid offset in ticks (None for the H26 rules),
            start-pose path (None, or the rest-start file whose actions[0, :6] is the grip-site pose at state 0),
            lever lengths of S (None for linear speed only), tail (None, or (K, number of grids) for the brake-and-hold tail),
            reg_weight of fit.

    Returns:
        tuple: Demo name, rule, h (K,), controls, decoded actions (M, 7), diagnostics dict, tail dict (None without tail).
    """
    path, name, rule, c, h_min, offset, start_path, lengths, tail, reg_weight = job
    with h5py.File(path, "r") as f:
        actions = f[f"data/{name}/actions"][:]
    rest = start_path is not None
    if rest:
        # Rest start: q_0 = eef[0] at t = 0 and actions[i] at t = 0.05 (i + 1). Row 0 is the pose only; it is never sent.
        with h5py.File(start_path, "r") as f:
            start = f[f"data/{name}/actions"][0]
        actions = np.concatenate([start[None], actions])
    # Index of the last raw action; with a tail, the rows after it are brake and hold poses.
    n_real = len(actions) - 1
    tail_info = None
    if tail is not None:
        actions, tail_info = tail_actions(actions, rule, c, h_min, lengths, *tail)
    if rule == "U":
        h, t0, n_pad = uniform_grid(len(actions), h_min, offset)
        if n_pad:
            actions = np.concatenate([actions, np.repeat(actions[-1:], n_pad, axis=0)])
    n = len(actions)
    p, r = actions[:, :3], Rotation.from_rotvec(actions[:, 3:6]).as_matrix()
    if rule != "U":
        if offset is None:
            h, t0 = rule_h(actions, rule, c, h_min, lengths), 0.0
        else:
            tau = grid_tau(speed_weight(actions, lengths=lengths), c, offset, h_min)
            h, t0 = np.diff(tau), tau[0]
    start = time.perf_counter()
    c0 = initialize(p, r, [], h, (len(h),), t0)
    t = CONTROL_DT * np.arange(n)
    # Fit targets are the commands strictly inside (t0, t_end), in time relative to knot 0.
    first = int(np.floor(t0 / CONTROL_DT + 1e-9)) + 1
    # With rest, H_0 = q_0 on the unshifted grid, so the fitted spline starts with zero velocity; shifted grids keep H_0 free.
    fix_h0 = bool(rest and t0 == 0)
    ctrl, diag = fit(c0, h, t[first:-1] - t0, p[first:-1], r[first:-1], n - first + 1, fix_h0=fix_h0, reg_weight=reg_weight)
    # Decoded on the covered commands, first .. N-1 (for grid offset 0, first = 1 and action 0 is q_0).
    # With rest, row 0 is eef[0] and is not a command, so the N original actions are rows 1 .. N.
    # With a tail, only the raw rows are decoded, so a replay sends the same commands as without it.
    covered = slice(first if rest or t0 > 0 else first - 1, n_real + 1)
    p_hat, r_hat = (np.asarray(a) for a in decode(ctrl, h, t[covered] - t0))
    # The gripper events are not knots, so the stored gripper column is kept unchanged.
    decoded = np.concatenate([p_hat, Rotation.from_matrix(r_hat).as_rotvec(), actions[covered, 6:7]], axis=1)
    pos_err = np.linalg.norm(p_hat - p[covered], axis=1)
    rot_err = Rotation.from_matrix(np.swapaxes(r_hat, 1, 2) @ r[covered]).magnitude()
    diag.update({
        "seconds": time.perf_counter() - start,
        "pos_rms_m": float(np.sqrt(np.mean(pos_err**2))),
        "rot_rms_rad": float(np.sqrt(np.mean(rot_err**2))),
        "t0": float(t0),
        "first_action": covered.start,
        "rest_start": rest,
        "fix_h0": fix_h0,
        "reg_weight": reg_weight,
        **inter_sample(ctrl, h, t[covered] - t0, p[covered], r[covered]),
    })
    if tail is not None:
        # Fit error on the brake and hold rows inside the fit range (the last row is the fixed end knot).
        rows = slice(max(first, n_real + 1), n - 1)
        tp, tr = (np.asarray(a) for a in decode(ctrl, h, t[rows] - t0))
        diag.update({
            "tail_pos_rms_m": float(np.sqrt(np.mean(np.sum((tp - p[rows]) ** 2, axis=1)))),
            "tail_rot_rms_rad": float(np.sqrt(np.mean(Rotation.from_matrix(np.swapaxes(tr, 1, 2) @ r[rows]).magnitude() ** 2))),
            "t_b": tail_info["t_b"], "n_brake": tail_info["n_brake"], "n_hold": tail_info["n_hold"],
        })
        tail_info = {**tail_info, "targets": actions, "n_real": n_real, "t_end_real": CONTROL_DT * n_real}
    # Each demo has a distinct (N, K) shape; evict its compiled XLA executables so worker RAM stays flat.
    jax.clear_caches()
    return name, rule, h, ctrl, decoded, diag, tail_info


def grid_job(job):
    """Fit one demo on one S grid and write it to its own file, so that an interrupted run can resume.

    Args:
        job (tuple): Output path, then the fit_job tuple.

    Returns:
        str: Summary line.
    """
    out, *fit_args = job
    name, _, h, ctrl, decoded, diag, tail_info = fit_job(tuple(fit_args))
    temporary = out.with_name(out.name + ".tmp")
    with h5py.File(temporary, "w") as g:
        for key, value in zip(("q_pos", "q_rot", "H_pos", "H_rot"), ctrl):
            g.create_dataset(key, data=value)
        g.create_dataset("h", data=h)
        g.create_dataset("actions", data=decoded)
        g.attrs.update({"demo": name, "offset": fit_args[5], "c": fit_args[3], "h_min": fit_args[4], "lengths": json.dumps(fit_args[7]),
                        "t0": diag["t0"], "first_action": diag["first_action"], "fix_h0": diag["fix_h0"],
                        "rest_start": diag["rest_start"], "reg_weight": fit_args[9], "diagnostics": json.dumps(diag)})
        if tail_info is not None:
            g.create_dataset("targets", data=tail_info["targets"])
            g.attrs.update({"n_real": tail_info["n_real"], "t_end_real": tail_info["t_end_real"], "t_b": tail_info["t_b"],
                            "n_brake": tail_info["n_brake"], "n_hold": tail_info["n_hold"], "v_end": tail_info["v_end"]})
    os.replace(temporary, out)
    return (f"{out.name}: K {len(h)}, t0 {diag['t0']:.3f} s, status {diag['status']}, pos RMS {1000 * diag['pos_rms_m']:.2f} mm, "
            f"rot RMS {1000 * diag['rot_rms_rad']:.2f} mrad ({diag['seconds']:.0f} s)")


def main():
    """Fit all jobs in parallel and write bezier_<tag>_<rule>.hdf5, or one file per demo and grid.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, default=root / "low_dim_abs_q0start.hdf5")
    parser.add_argument("--demos", nargs="+", default=["demo_189", "demo_82", "demo_66", "demo_16", "demo_137"],
                        help='Demonstration names, or "all"')
    parser.add_argument("--c", type=float, default=3.10)
    parser.add_argument("--h-min", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rules", nargs="+", default=["S", "E"], choices=["S", "E", "U"])
    parser.add_argument("--tag", default="h26", help="Output files are bezier_<tag>_<rule>.hdf5")
    parser.add_argument("--grids", type=int, default=0, help="S or U only: fit on this many shifted grids, offsets i / grids")
    parser.add_argument("--out-dir", type=Path, help="With --grids: one file <demo>_g<i>.hdf5 per fit; existing files are skipped")
    parser.add_argument("--rest-start", type=Path, nargs="?", const=root / "low_dim_abs_q0start.hdf5",
                        help="Fit --actions (the raw absolute file) from a rest start; the start pose is actions[0, :6] of this file")
    parser.add_argument("--brake-tail", action="store_true",
                        help="With --rest-start and --grids: append brake and hold actions before the fit (T2-pre)")
    parser.add_argument("--k", type=int, default=3, help="With --brake-tail: segments per window K")
    parser.add_argument("--lengths", type=float, nargs="+", default=None,
                        help="S (and E's matched K): lever lengths L (m), empty gripper then each held object, e.g. 0.01 0.165 0.10; default: linear speed only")
    parser.add_argument("--reg-weight", type=float, default=0.0, help="Weight of the endpoint-acceleration penalty of the fit")
    args = parser.parse_args()
    if args.grids and args.rules not in (["S"], ["U"]):
        parser.error("--grids needs --rules S or U")
    if args.rest_start is not None:
        if args.actions.resolve() == args.rest_start.resolve():
            parser.error("--rest-start needs the raw absolute file as --actions, not the start-pose file")
    if args.brake_tail and (args.rest_start is None or not args.grids):
        parser.error("--brake-tail needs --rest-start and --grids")
    start = None if args.rest_start is None else str(args.rest_start)
    if args.demos == ["all"]:
        with h5py.File(args.actions, "r") as f:
            # Numeric order; bezier_rfm.datasets.robomimic.demo_keys would import robomimic in every worker.
            args.demos = sorted(f["data"].keys(), key=lambda key: int(key.split("_")[1]))
    if args.grids:
        if args.out_dir is None:
            parser.error("--grids needs --out-dir")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tail = (args.k, args.grids) if args.brake_tail else None
        jobs = [(args.out_dir / f"{name}_g{i}.hdf5", str(args.actions), name, args.rules[0], args.c, args.h_min, i / args.grids, start, args.lengths, tail, args.reg_weight)
                for name in args.demos for i in range(args.grids)]
        total = len(jobs)
        jobs = [job for job in jobs if not job[0].exists()]
        print(f"{len(jobs)} fits to run ({total - len(jobs)} already exist, {total} total)", flush=True)
        t_all = time.perf_counter()
        with get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool:
            for done, line in enumerate(pool.imap_unordered(grid_job, jobs), 1):
                elapsed = time.perf_counter() - t_all
                eta = elapsed * (len(jobs) - done) / done
                print(f"[{done}/{len(jobs)}] {line} | elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
        return
    outputs = {rule: root / f"bezier_{args.tag}_{rule}.hdf5" for rule in args.rules}
    for out in outputs.values():
        if out.exists():
            raise FileExistsError(f"{out} exists. Delete it first to write it again")

    jobs = [(str(args.actions), name, rule, args.c, args.h_min, None, start, args.lengths, None, args.reg_weight) for rule in args.rules for name in args.demos]
    order = {name: i for i, name in enumerate(args.demos)}
    print(f"{len(jobs)} fits to run", flush=True)
    t_all = time.perf_counter()
    results = []
    # JAX is not fork-safe once started, so the workers are spawned; recycling workers returns XLA arenas to the OS.
    with get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool:
        for res in pool.imap_unordered(fit_job, jobs):
            results.append(res)
            name, r, h, _, _, diag, _ = res
            elapsed = time.perf_counter() - t_all
            print(f"[{len(results)}/{len(jobs)}] {r} {name}: K {len(h)}, status {diag['status']}, "
                  f"pos RMS {1000 * diag['pos_rms_m']:.2f} mm, rot RMS {1000 * diag['rot_rms_rad']:.2f} mrad "
                  f"({diag['seconds']:.0f} s, elapsed {elapsed / 60:.1f} min)", flush=True)
    results.sort(key=lambda res: (args.rules.index(res[1]), order[res[0]]))
    with h5py.File(args.actions, "r") as f:
        env_args = f["data"].attrs["env_args"]
    for rule, out in outputs.items():
        temporary = out.with_name(out.name + ".tmp")
        with h5py.File(temporary, "w") as g:
            data = g.create_group("data")
            data.attrs["env_args"] = env_args
            data.attrs["bezier"] = json.dumps({"rule": rule, "c": args.c, "h_min": args.h_min, "rest_start": start,
                                              "lengths": args.lengths, "reg_weight": args.reg_weight})
            for name, r, h, ctrl, decoded, diag, _ in results:
                if r != rule:
                    continue
                group = data.create_group(name)
                group.create_dataset("actions", data=decoded)
                bezier = group.create_group("bezier")
                for key, value in zip(("q_pos", "q_rot", "H_pos", "H_rot"), ctrl):
                    bezier.create_dataset(key, data=value)
                bezier.attrs["h"] = h
                bezier.attrs["diagnostics"] = json.dumps(diag)
        os.replace(temporary, out)
        out.chmod(0o400)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
