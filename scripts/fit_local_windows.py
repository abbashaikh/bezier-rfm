"""Fit a fresh K-segment S-fit Bézier window (tau0 = 0) at every 20 Hz anchor of each Tool Hang demo, one resumable file per demo
(docs/tool_hang/local_tau0_fit_plan.md)."""

import os

# Must be set before JAX/NumPy start. Small fits run faster on CPU, and 1 thread per worker prevents core oversubscription.
os.environ["JAX_PLATFORMS"] = "cpu"
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

jax.config.update("jax_enable_x64", True)

# add_gripper_channel imports fit_gripper as a top-level module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_gripper import design, ramp  # noqa: E402

from bezier_rfm.fitting import bezier, gripper  # noqa: E402
from bezier_rfm.fitting.density import speed_weight  # noqa: E402
from bezier_rfm.fitting.fit import CONTROL_DT, fit, initialize  # noqa: E402
from bezier_rfm.fitting.tail import brake_and_hold  # noqa: E402

MAX_STEPS = 20
GRIP_REG = 1e-3  # ridge weight per gripper control, toward the ramp at the control's time
TICKS = CONTROL_DT * np.arange(1, MAX_STEPS + 1)


def speed_clock(aug, c, h_min):
    """Return the cumulative S-fit clock of the augmented actions.

    Args:
        aug (np.ndarray): Augmented actions, shape (A, 7).
        c (float): Clock constant.
        h_min (float): Shortest segment, s.

    Returns:
        np.ndarray: Clock s at each row, shape (A,).
    """
    rate = np.minimum(speed_weight(aug, lengths=None), c / h_min) / c
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * CONTROL_DT)])


def load_demo(actions_path, start_path, name, c, k, h_min):
    """Build the rest-start actions with the shortest brake-and-hold tail that gives the last anchor K + 0.5 ticks.

    Args:
        actions_path (str): Raw absolute-action file.
        start_path (str): Rest-start file whose actions[0, :6] is the start pose.
        name (str): Demo name.
        c (float): Clock constant.
        k (int): Segments per window.
        h_min (float): Shortest segment, s.

    Returns:
        tuple: Augmented actions (A, 7), clock s (A,), raw length L, and the brake_and_hold info dict.
    """
    with h5py.File(actions_path, "r") as f:
        raw = f[f"data/{name}/actions"][:]
    with h5py.File(start_path, "r") as f:
        start = f[f"data/{name}/actions"][0]
    n_real = len(raw)
    full = np.concatenate([np.r_[start[:6], raw[0, 6]][None], raw])
    n_hold = 3 * k
    while True:
        aug, info = brake_and_hold(full, n_hold)
        s = speed_clock(aug, c, h_min)
        # The last anchor is row L - 2; its K-th tick must lie inside the tail.
        if s[-1] - s[n_real - 2] >= k + 0.5:
            return aug, s, n_real, info
        n_hold += 3


def pose_at(p, r, t_grid, t):
    """Interpolate a pose on the 20 Hz grid: linear in position, SLERP in rotation.

    Args:
        p (np.ndarray): Positions, shape (A, 3).
        r (np.ndarray): Rotations, shape (A, 3, 3).
        t_grid (np.ndarray): Row times, shape (A,).
        t (float): Query time, s.

    Returns:
        tuple: Position (3,) and rotation (3, 3).
    """
    j = int(np.searchsorted(t_grid, t - 1e-9, side="left"))
    if abs(t_grid[j] - t) <= 1e-9:
        return p[j], r[j]
    a = (t - t_grid[j - 1]) / CONTROL_DT
    rel = Rotation.from_matrix(r[j - 1].T @ r[j]).as_rotvec()
    return (1 - a) * p[j - 1] + a * p[j], r[j - 1] @ Rotation.from_rotvec(a * rel).as_matrix()


def fit_grip_controls(h, t, target, fix_g0, prior, reg):
    """Fit the gripper controls by least squares with a ridge pull toward prior values, optionally with G_0 = g_0.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Target times relative to knot 0, shape (M,).
        target (np.ndarray): Target values, shape (M,).
        fix_g0 (bool): Whether the first handle equals the first knot value.
        prior (np.ndarray): Prior values of (g_0..g_K, G_0..G_K), shape (2 (K + 1),).
        reg (float): Ridge weight per control.

    Returns:
        tuple: Knot values g, shape (K + 1,), and handles G, shape (K + 1,).
    """
    k1 = len(h) + 1
    # g_K and G_K appear only in the last segment, which can hold 1-2 rows; without the ridge they can reach |g| ~ 1e4.
    a = np.concatenate([design(h, t), np.sqrt(reg) * np.eye(2 * k1)])
    b = np.concatenate([target, np.sqrt(reg) * prior])
    if fix_g0:
        # G_0 = g_0: merge the G_0 column into the g_0 column and solve without it.
        a[:, 0] += a[:, k1]
        a = np.delete(a, k1, axis=1)
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    if fix_g0:
        x = np.insert(x, k1, x[0])
    return x[:k1], x[k1:]


def fit_grip(t_idx, t_aug, tk, g_ramp, grip_reg):
    """Fit the gripper channel of one window and pack its T_P = 2K + 2 tokens.

    Args:
        t_idx (int): Anchor row of the augmented actions.
        t_aug (np.ndarray): Row times, shape (A,).
        tk (np.ndarray): Knot times from the anchor, shape (K + 1,).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        grip_reg (float): Ridge weight per control.

    Returns:
        np.ndarray: Gripper tokens, shape (T_P,).
    """
    t_now, h, fix_h0 = t_aug[t_idx], np.diff(tk), t_idx == 0
    # Row 0 is the synthetic rest pose, not a command; for t_idx > 0 the anchor row is a real command.
    lo = t_now + 1e-9 if fix_h0 else t_now - 1e-9
    g_rows = np.flatnonzero((t_aug >= lo) & (t_aug <= t_now + tk[-1] + 1e-9))
    # Prior: the ramp at each control's own time (knots at tk, handles a third into their segment, G_K past the end).
    t_ctrl = np.r_[tk, tk + np.r_[h, h[-1]] / 3.0] + t_now
    prior = np.interp(t_ctrl, t_aug[1:], g_ramp)
    g, big_g = fit_grip_controls(h, t_aug[g_rows] - t_now, g_ramp[g_rows - 1], fix_h0, prior, grip_reg)
    k = len(h)
    grip = np.zeros(2 * k + 2)
    grip[0], grip[1::2], grip[2::2] = 2 * g[0] - big_g[0], g, big_g[:k]
    return grip


def fit_window(t_idx, t_aug, s_aug, p_aug, r_aug, g_ramp, k, reg_weight, grip_reg):
    """Fit one tau0 = 0 window at anchor row t_idx and pack its T_P = 2K + 2 tokens.

    Args:
        t_idx (int): Anchor row of the augmented actions.
        t_aug (np.ndarray): Row times, shape (A,).
        s_aug (np.ndarray): Clock, shape (A,).
        p_aug (np.ndarray): Positions, shape (A, 3).
        r_aug (np.ndarray): Rotations, shape (A, 3, 3).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        k (int): Segments per window.
        reg_weight (float): Endpoint-acceleration penalty of fit.
        grip_reg (float): Ridge weight per gripper control.

    Returns:
        tuple: pos (T_P, 3), rot (T_P, 3, 3), grip (T_P,), tau (T_P,), h (K,), fit diagnostics dict.
    """
    t_now = t_aug[t_idx]
    # tk[0] is set directly: np.interp at an exact sample can return the end of the interval before it.
    tk = np.r_[0.0, np.interp(s_aug[t_idx] + np.arange(1, k + 1), s_aug, t_aug) - t_now]
    h = np.diff(tk)
    t_end = t_now + tk[-1]
    j_end = int(np.searchsorted(t_aug, t_end - 1e-9, side="left"))
    assert j_end < len(t_aug), f"anchor {t_idx}: window end {t_end:.3f} s is past the tail"
    rows = np.flatnonzero((t_aug > t_now + 1e-9) & (t_aug < t_end - 1e-9))
    t_loc = t_aug[rows] - t_now
    fix_h0 = t_idx == 0

    c0 = initialize(p_aug[t_idx:j_end + 1], r_aug[t_idx:j_end + 1], [], h, (k,), 0.0)
    # initialize puts q_K on row j_end; the window ends between two rows, and fit holds q_0 and q_K fixed.
    c0.q_pos[-1], c0.q_rot[-1] = pose_at(p_aug, r_aug, t_aug, t_end)
    c, diag = fit(c0, h, t_loc, p_aug[rows], r_aug[rows], len(rows) + 2, fix_h0=fix_h0, reg_weight=reg_weight)

    # Incoming handle H2[-1]: reflection of H1[0] across q[0]; Exp(-Log(A)) = A^T, so R = q H^T q.
    h2_pos = 2 * c.q_pos[0] - c.h_pos[0]
    h2_rot = c.q_rot[0] @ c.h_rot[0].T @ c.q_rot[0]
    t_p = 2 * k + 2
    pos, rot, tau = np.zeros((t_p, 3)), np.zeros((t_p, 3, 3)), np.zeros(t_p)
    pos[0], rot[0], tau[0] = h2_pos, h2_rot, -h[0] / 3.0
    pos[1::2], rot[1::2], tau[1::2] = c.q_pos, c.q_rot, tk
    pos[2::2], rot[2::2], tau[2::2] = c.h_pos[:k], c.h_rot[:k], tk[:-1] + h / 3.0
    return pos, rot, fit_grip(t_idx, t_aug, tk, g_ramp, grip_reg), tau, h, diag


@jax.jit
def _decode_poses(pos, rot, h, t):
    # Dummy H1[K] = q[K]: it shapes only segment K - 1, which is never executed since M < K.
    knots, handles = np.arange(1, pos.shape[1], 2), np.arange(2, pos.shape[1], 2)

    def one(p, r, hh, tt):
        c = bezier.Controls(p[knots], r[knots], jnp.concatenate([p[handles], p[-1:]]), jnp.concatenate([r[handles], r[-1:]]))
        return bezier.decode(c, hh, tt)

    return jax.vmap(one)(pos, rot, h, t)


def decode_windows(pos, rot, grip, tau, m, batch=256):
    """Decode packed windows at the MAX_STEPS ticks 0.05 .. 1.0 s after their anchor.

    Args:
        pos (np.ndarray): Token positions, shape (N, T_P, 3).
        rot (np.ndarray): Token rotations, shape (N, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (N, T_P).
        tau (np.ndarray): Token times in s, shape (N, T_P).
        m (int): Executed segments per window.
        batch (int): Windows per jitted call.

    Returns:
        tuple: Positions (N, MAX_STEPS, 3), rotations (N, MAX_STEPS, 3, 3), gripper (N, MAX_STEPS), n_plan (N,).
    """
    knots, handles = np.arange(1, pos.shape[1], 2), np.arange(2, pos.shape[1], 2)
    h = np.diff(tau[:, knots], axis=1)
    t_exec = h[:, :m].sum(1)
    n_plan = np.clip(np.floor(t_exec / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
    # Ticks past the executed segments are clipped to t_exec; callers use only ticks 1 .. n_plan.
    t = np.minimum(TICKS[None], t_exec[:, None])
    n = len(pos)
    # Pad to a fixed batch so that one compiled shape serves every demo.
    pad = -n % batch
    padded = [np.concatenate([a, np.repeat(a[-1:], pad, axis=0)]) for a in (pos, rot, h, t)]
    out_p, out_r = [], []
    for i in range(0, n + pad, batch):
        p_hat, r_hat = _decode_poses(*(a[i:i + batch] for a in padded))
        out_p.append(np.asarray(p_hat))
        out_r.append(np.asarray(r_hat))
    g_hat = np.stack([gripper.decode(g[knots], np.r_[g[handles], g[-1]], hh, tt) for g, hh, tt in zip(grip, h, t)])
    return np.concatenate(out_p)[:n], np.concatenate(out_r)[:n], g_hat, n_plan


def window_errors(dec, n_plan, aug, n_real):
    """Compare decoded ticks 1 .. n_plan with the commanded rows, real rows only.

    Args:
        dec (tuple): Positions (N, MAX_STEPS, 3), rotations (N, MAX_STEPS, 3, 3), gripper (N, MAX_STEPS).
        n_plan (np.ndarray): Executed steps per window, shape (N,).
        aug (np.ndarray): Augmented actions, shape (A, 7).
        n_real (int): Raw length L; real commands are rows 1 .. L.

    Returns:
        tuple: Position error (m), rotation error (rad), gripper agreement (bool), all (N, MAX_STEPS), and the valid mask (N, MAX_STEPS).
    """
    p_hat, r_hat, g_hat = dec
    n = len(n_plan)
    step = np.arange(1, MAX_STEPS + 1)
    row = np.arange(n)[:, None] + step[None]
    valid = (step[None] <= n_plan[:, None]) & (row <= n_real)
    row = np.minimum(row, len(aug) - 1)
    r_tgt = Rotation.from_rotvec(aug[row.ravel(), 3:6]).as_matrix().reshape(n, MAX_STEPS, 3, 3)
    pos_err = np.linalg.norm(p_hat - aug[row, :3], axis=-1)
    rot_err = Rotation.from_matrix((np.swapaxes(r_hat, -1, -2) @ r_tgt).reshape(-1, 3, 3)).magnitude().reshape(n, MAX_STEPS)
    agree = np.where(g_hat > 0.0, 1.0, -1.0) == aug[row, 6]
    return pos_err, rot_err, agree, valid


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
            data.create_group(path.stem).create_dataset("actions", data=actions)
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
