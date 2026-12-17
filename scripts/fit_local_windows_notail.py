"""Fit tail-free K-segment S-fit Bézier windows (tau0 = 0) at every 20 Hz anchor of each Tool Hang demo, with partial windows
and a token valid mask near the demo end, one resumable file per demo (docs/tool_hang/local_tau0_notail_mask_plan.md)."""

import os

# Must be set before JAX/NumPy start. Small fits run faster on CPU, and 1 thread per worker prevents core oversubscription.
os.environ["JAX_PLATFORMS"] = "cpu"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import h5py
import jax
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_gripper import ramp  # noqa: E402
from fit_local_windows import GRIP_REG, MAX_STEPS, decode_windows, fit_grip_controls, pose_at, speed_clock, window_errors  # noqa: E402

from bezier_rfm.fitting.fit import CONTROL_DT, fit, initialize  # noqa: E402

GRIP_WARN = 5.0  # |grip| above this flags an ill-conditioned gripper fit


def load_demo_notail(actions_path, start_path, name, c, h_min):
    """Build the rest-start actions without a tail and their S-fit clock.

    Args:
        actions_path (str): Raw absolute-action file.
        start_path (str): Rest-start file whose actions[0, :6] is the start pose.
        name (str): Demo name.
        c (float): Clock constant.
        h_min (float): Shortest segment, s.

    Returns:
        tuple: Actions (L + 1, 7), clock s (L + 1,), raw length L.
    """
    with h5py.File(actions_path, "r") as f:
        raw = f[f"data/{name}/actions"][:]
    with h5py.File(start_path, "r") as f:
        start = f[f"data/{name}/actions"][0]
    full = np.concatenate([np.r_[start[:6], raw[0, 6]][None], raw])
    return full, speed_clock(full, c, h_min), len(raw)


def fit_grip_notail(t_idx, t_all, tk, g_ramp, grip_reg):
    """Fit the gripper controls of one window, including the end handle G[k_valid].

    Args:
        t_idx (int): Anchor row.
        t_all (np.ndarray): Row times, shape (A,).
        tk (np.ndarray): Knot times from the anchor, shape (k_valid + 1,).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        grip_reg (float): Ridge weight per control.

    Returns:
        tuple: Knot values g, shape (k_valid + 1,), and handles G, shape (k_valid + 1,).
    """
    t_now, h, fix_h0 = t_all[t_idx], np.diff(tk), t_idx == 0
    # Same rows and prior as fit_local_windows.fit_grip.
    lo = t_now + 1e-9 if fix_h0 else t_now - 1e-9
    g_rows = np.flatnonzero((t_all >= lo) & (t_all <= t_now + tk[-1] + 1e-9))
    t_ctrl = np.r_[tk, tk + np.r_[h, h[-1]] / 3.0] + t_now
    prior = np.interp(t_ctrl, t_all[1:], g_ramp)
    return fit_grip_controls(h, t_all[g_rows] - t_now, g_ramp[g_rows - 1], fix_h0, prior, grip_reg)


def fit_window(t_idx, k_valid, t_all, s, p, r, g_ramp, k, reg_weight, grip_reg):
    """Fit one tau0 = 0 window with k_valid segments and pack it into T_P = 2K + 2 tokens with a valid mask.

    Args:
        t_idx (int): Anchor row.
        k_valid (int): Real segments in the window, 1 .. K.
        t_all (np.ndarray): Row times, shape (A,).
        s (np.ndarray): Clock, shape (A,).
        p (np.ndarray): Positions, shape (A, 3).
        r (np.ndarray): Rotations, shape (A, 3, 3).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        k (int): Segments per window K.
        reg_weight (float): Endpoint-acceleration penalty of fit.
        grip_reg (float): Ridge weight per gripper control.

    Returns:
        tuple: pos (T_P, 3), rot (T_P, 3, 3), grip (T_P,), tau (T_P,), h (K,), valid mask (T_P,), fit diagnostics dict.
    """
    t_now = t_all[t_idx]
    tk = np.r_[0.0, np.interp(s[t_idx] + np.arange(1, k_valid + 1), s, t_all) - t_now]
    h = np.diff(tk)
    t_end = t_now + tk[-1]
    j_end = int(np.searchsorted(t_all, t_end - 1e-9, side="left"))
    rows = np.flatnonzero((t_all > t_now + 1e-9) & (t_all < t_end - 1e-9))
    fix_h0 = t_idx == 0

    c0 = initialize(p[t_idx:j_end + 1], r[t_idx:j_end + 1], [], h, (k_valid,), 0.0)
    c0.q_pos[-1], c0.q_rot[-1] = pose_at(p, r, t_all, t_end)
    c, diag = fit(c0, h, t_all[rows] - t_now, p[rows], r[rows], len(rows) + 2, fix_h0=fix_h0, reg_weight=reg_weight)
    g, big_g = fit_grip_notail(t_idx, t_all, tk, g_ramp, grip_reg)

    t_p = 2 * k + 2
    # A full window drops H1[K]; a partial window keeps H1[k_valid], timed with h[k_valid] := h[k_valid - 1] (rho = 1).
    n_h = k if k_valid == k else k_valid + 1
    n_valid = 2 * n_h + 2 if k_valid == k else 2 * n_h + 1
    # Masked suffix slots repeat q[k_valid] and its time, so every value stays finite.
    pos, rot = np.repeat(c.q_pos[-1:], t_p, 0), np.repeat(c.q_rot[-1:], t_p, 0)
    grip, tau = np.full(t_p, g[-1]), np.full(t_p, tk[-1])
    # Incoming handle H2[-1]: reflection of H1[0] across q[0]; Exp(-Log(A)) = A^T, so R = q H^T q.
    pos[0], rot[0] = 2 * c.q_pos[0] - c.h_pos[0], c.q_rot[0] @ c.h_rot[0].T @ c.q_rot[0]
    grip[0], tau[0] = 2 * g[0] - big_g[0], -h[0] / 3.0
    knots, handles = slice(1, 2 * k_valid + 2, 2), slice(2, 2 * n_h + 1, 2)
    pos[knots], rot[knots], grip[knots], tau[knots] = c.q_pos, c.q_rot, g, tk
    pos[handles], rot[handles], grip[handles] = c.h_pos[:n_h], c.h_rot[:n_h], big_g[:n_h]
    tau[handles] = tk[:n_h] + np.r_[h, h[-1]][:n_h] / 3.0
    h_out = np.zeros(k)
    h_out[:k_valid] = h
    return pos, rot, grip, tau, h_out, np.arange(t_p) < n_valid, diag


def decode_notail(pos, rot, grip, tau, k_valid, m):
    """Decode packed windows, partial ones included, at the MAX_STEPS ticks after their anchor.

    Args:
        pos (np.ndarray): Token positions, shape (N, T_P, 3).
        rot (np.ndarray): Token rotations, shape (N, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (N, T_P).
        tau (np.ndarray): Token times in s, shape (N, T_P).
        k_valid (np.ndarray): Real segments per window, shape (N,).
        m (int): Executed segments per window.

    Returns:
        tuple: Positions (N, MAX_STEPS, 3), rotations (N, MAX_STEPS, 3, 3), gripper (N, MAX_STEPS), n_plan (N,).
    """
    knots = np.arange(1, tau.shape[1], 2)
    k = len(knots) - 1
    h = np.diff(tau[:, knots], axis=1)
    seg = np.arange(k)[None]
    # Decode only: h[k_valid:] := h[k_valid - 1] gives rho = 1 at q[k_valid], so the fitted H1[k_valid] decodes exactly.
    h_dec = np.where(seg < k_valid[:, None], h, h[np.arange(len(h)), k_valid - 1][:, None])
    tau_dec = tau.copy()
    tau_dec[:, knots] = np.c_[np.zeros(len(h)), np.cumsum(h_dec, axis=1)]
    p_hat, r_hat, g_hat, n_plan = decode_windows(pos, rot, grip, tau_dec, m)
    # Ticks past the real segments decode dummy controls; cut n_plan at min(m, k_valid).
    t_exec = (h_dec * (seg < np.minimum(m, k_valid)[:, None])).sum(1)
    n_real_plan = np.clip(np.floor(t_exec / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
    return p_hat, r_hat, g_hat, np.minimum(n_plan, n_real_plan)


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
    windows = [fit_window(i, kv, t_all, s, p_all, r_all, g_ramp, k, reg_weight, grip_reg) for i, kv in zip(t_idx, k_valid)]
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
            data.create_group(path.stem).create_dataset("actions", data=actions)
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
