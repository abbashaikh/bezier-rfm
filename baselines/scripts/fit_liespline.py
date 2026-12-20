"""Fit Tool Hang demos with LieSpline-DP cumulative SE(3) B-splines (unweighted and contact-event weighted)."""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import scipy.optimize as so
import scipy.sparse as ss
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

from bezier_rfm.datasets.robomimic import demo_keys, load_demo_model, make_env

CONTROL_DT = 0.05
DEGREE = 3
# Tool Hang settings from LieSpline-DP config/task/tool_hang/_bspline_se3.yaml.
WEIGHT_CFG = {
    "base_weight": 1.0,
    "proximity_weight": 3.0,
    "proximity_neighborhood": 3,
    "contact_weight": 32.0,
    "contact_neighborhood": 1,
    "gripper_switch_weight": 32.0,
    "gripper_switch_neighborhood": 2,
    "torque_delta_weight": 0.2,
    "ema_alpha": 0.35,
    "mad_multiplier": 6.0,
    "min_force_delta_threshold": 1e-6,
    "warmup_steps": 1,
    "cooldown_steps": 2,
    "body_name_patterns": ["eef", "gripper", "finger", "hand"],
    "exclude_body_name_patterns": ["camera", "mount", "base", "world"],
}
WORKER = {}


def hat(phi):
    """Map rotation vectors to skew-symmetric matrices.

    Args:
        phi (np.ndarray): Rotation vectors, shape (..., 3).

    Returns:
        np.ndarray: Skew matrices, shape (..., 3, 3).
    """
    x, y, z = phi[..., 0], phi[..., 1], phi[..., 2]
    o = np.zeros_like(x)
    return np.stack([o, -z, y, z, o, -x, -y, x, o], axis=-1).reshape(phi.shape[:-1] + (3, 3))


def se3_exp(xi):
    """Map twists [rho, phi] to SE(3) transforms.

    Args:
        xi (np.ndarray): Twists, shape (..., 6).

    Returns:
        np.ndarray: Transforms, shape (..., 4, 4).
    """
    rho, phi = xi[..., :3], xi[..., 3:]
    k = hat(phi)
    k2 = k @ k
    th2 = np.sum(phi * phi, axis=-1)[..., None, None]
    th = np.sqrt(th2)
    small = th2 < 1e-12
    th2s, ths = np.where(small, 1.0, th2), np.where(small, 1.0, th)
    # Taylor series below 1e-6 rad, as in LieSpline-DP se3_util.
    a = np.where(small, 1.0 - th2 / 6.0 + th2**2 / 120.0, np.sin(ths) / ths)
    b = np.where(small, 0.5 - th2 / 24.0 + th2**2 / 720.0, (1.0 - np.cos(ths)) / th2s)
    c = np.where(small, 1.0 / 6.0 - th2 / 120.0 + th2**2 / 5040.0, (ths - np.sin(ths)) / (th2s * ths))
    eye = np.eye(3)
    out = np.zeros(xi.shape[:-1] + (4, 4))
    out[..., :3, :3] = eye + a * k + b * k2
    out[..., :3, 3] = ((eye + b * k + c * k2) @ rho[..., None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def se3_log(T):
    """Map SE(3) transforms to twists [rho, phi].

    Args:
        T (np.ndarray): Transforms, shape (..., 4, 4).

    Returns:
        np.ndarray: Twists, shape (..., 6).
    """
    batch = T.shape[:-2]
    phi = Rotation.from_matrix(T[..., :3, :3].reshape(-1, 3, 3)).as_rotvec().reshape(batch + (3,))
    k = hat(phi)
    th2 = np.sum(phi * phi, axis=-1)[..., None, None]
    th = np.sqrt(th2)
    small = th2 < 1e-12
    th2s, ths = np.where(small, 1.0, th2), np.where(small, 1.0, th)
    c = np.where(small, 1.0 / 12.0 + th2 / 720.0 + th2**2 / 30240.0, 1.0 / th2s - (1.0 + np.cos(ths)) / (2.0 * ths * np.sin(ths)))
    rho = ((np.eye(3) - 0.5 * k + c * (k @ k)) @ T[..., :3, 3:4])[..., 0]
    return np.concatenate([rho, phi], axis=-1)


def se3_inv(T):
    """Invert SE(3) transforms.

    Args:
        T (np.ndarray): Transforms, shape (..., 4, 4).

    Returns:
        np.ndarray: Inverse transforms, shape (..., 4, 4).
    """
    rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = rt
    out[..., :3, 3] = -(rt @ T[..., :3, 3:4])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def actions_to_poses(actions):
    """Convert absolute [pos, rotvec] actions to SE(3) transforms.

    Args:
        actions (np.ndarray): Actions, shape (N, >=6).

    Returns:
        np.ndarray: Transforms, shape (N, 4, 4).
    """
    T = np.zeros((len(actions), 4, 4))
    T[:, :3, :3] = Rotation.from_rotvec(actions[:, 3:6]).as_matrix()
    T[:, :3, 3] = actions[:, :3]
    T[:, 3, 3] = 1.0
    return T


def cumulative_basis(phase, n_ctrl):
    """Build the B-spline design matrix and cumulative basis on the uniform knots 0..n_ctrl+degree.

    Args:
        phase (np.ndarray): Spline phases in [degree, n_ctrl], shape (T,).
        n_ctrl (int): Number of control poses.

    Returns:
        tuple: Design matrix, shape (T, n_ctrl), and cumulative basis, shape (T, n_ctrl - 1).
    """
    knots = np.arange(n_ctrl + DEGREE + 1, dtype=np.float64)
    design = BSpline.design_matrix(phase, knots, DEGREE).toarray()
    cum = np.cumsum(design[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return design, cum


def eval_spline(ctrl, phase, cum):
    """Evaluate T(s) = Q_0 prod_j Exp(lambda_j(s) Log(Q_{j-1}^-1 Q_j)) on SE(3).

    Args:
        ctrl (np.ndarray): Control poses, shape (L, 4, 4).
        phase (np.ndarray): Spline phases, shape (T,).
        cum (np.ndarray): Cumulative basis, shape (T, L - 1).

    Returns:
        np.ndarray: Spline poses, shape (T, 4, 4).
    """
    inc = se3_log(se3_inv(ctrl[:-1]) @ ctrl[1:])
    # On uniform knots, phase s in [m, m+1) has lambda_j = 1 for j <= m-3 and only j = m-2..m active.
    m = np.minimum(np.floor(phase).astype(int), len(ctrl) - 1)
    rows = np.arange(len(phase))
    out = ctrl[m - DEGREE].copy()
    for j in range(DEGREE - 1, -1, -1):
        col = m - 1 - j
        out = out @ se3_exp(cum[rows, col][:, None] * inc[col])
    return out


def fit_spline(poses, start_pose, stride, weights, max_nfev):
    """Fit a cumulative Lie-group cubic B-spline with p start controls fixed to start_pose and p end controls to the last pose.

    Args:
        poses (np.ndarray): Target poses (already padded), shape (N, 4, 4).
        start_pose (np.ndarray): Pose at phase p, shape (4, 4).
        stride (int): Dense steps per control interval S.
        weights (np.ndarray): Per-step fit weights, shape (N,).
        max_nfev (int): Function evaluation limit for least_squares.

    Returns:
        tuple: Control poses, shape (L, 4, 4), phases, shape (N,), and nfev (int).
    """
    n = len(poses)
    n_ctrl = max(DEGREE + int(np.ceil(n / stride)), 2 * (DEGREE + 1))
    phase = DEGREE + (np.arange(n, dtype=np.float64) + 1.0) / stride
    design, cum = cumulative_basis(phase, n_ctrl)
    w = np.sqrt(weights)[:, None]

    # Linear least squares in the start-pose tangent chart initializes the nonlinear fit.
    tan = se3_log(se3_inv(start_pose) @ poses)
    tcp = np.zeros((n_ctrl, 6))
    tcp[-DEGREE:] = tan[-1]
    lo, hi = DEGREE, n_ctrl - DEGREE
    resid = tan - design[:, :lo] @ tcp[:lo] - design[:, hi:] @ tcp[hi:]
    tcp[lo:hi] = np.linalg.lstsq(design[:, lo:hi] * w, resid * w, rcond=None)[0]

    inv_poses = se3_inv(poses)

    def unpack(free):
        cand = tcp.copy()
        cand[lo:hi] = free.reshape(-1, 6)
        return start_pose @ se3_exp(cand)

    def residual(free):
        # Translation and rotation scales are both 1.0 (1 m == 1 rad), as in the Tool Hang config.
        return (se3_log(inv_poses @ eval_spline(unpack(free), phase, cum)) * w).reshape(-1)

    support = np.abs(design[:, lo:hi]) > 1e-14
    rows, cols = np.nonzero(np.repeat(np.repeat(support, 6, axis=0), 6, axis=1))
    sparsity = ss.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(6 * n, 6 * (hi - lo)))
    res = so.least_squares(residual, tcp[lo:hi].reshape(-1), jac_sparsity=sparsity, max_nfev=max_nfev, method="trf")
    return unpack(res.x), phase, int(res.nfev)


def ema_sequence(x, alpha):
    """Apply a causal exponential moving average along axis 0.

    Args:
        x (np.ndarray): Sequence, shape (T, ...).
        alpha (float): Weight of the new sample.

    Returns:
        np.ndarray: Smoothed sequence, shape (T, ...).
    """
    out = np.array(x, dtype=np.float64)
    for i in range(1, len(out)):
        out[i] = alpha * out[i] + (1.0 - alpha) * out[i - 1]
    return out


def select_events(score, threshold, cooldown, warmup):
    """Pick the peak of each above-threshold run, merging peaks closer than the cooldown.

    Args:
        score (np.ndarray): Event score, shape (T,).
        threshold (float): Score threshold.
        cooldown (int): Minimum index gap between kept events.
        warmup (int): Leading steps that cannot be events.

    Returns:
        np.ndarray: Event indices, shape (E,).
    """
    mask = score > threshold
    mask[:warmup] = False
    cands, i = [], 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < len(mask) and mask[i]:
            i += 1
        cands.append(start + int(np.argmax(score[start:i])))
    sel = []
    for idx in cands:
        if sel and idx - sel[-1] <= cooldown:
            if score[idx] > score[sel[-1]]:
                sel[-1] = idx
            continue
        sel.append(idx)
    return np.asarray(sel, dtype=np.int64)


def contact_weights(wrench, gripper, cfg):
    """Build LieSpline-DP cfrc_ext-delta and gripper-switch fit weights.

    Args:
        wrench (np.ndarray): cfrc_ext of selected bodies, [torque, force], shape (T, B, 6).
        gripper (np.ndarray): Gripper commands, shape (T,).
        cfg (dict): Weight settings.

    Returns:
        tuple: Weights, shape (T,), contact event indices, shape (E,), and gripper switch indices, shape (G,).
    """
    smooth = ema_sequence(wrench, cfg["ema_alpha"])
    delta = np.zeros_like(smooth)
    delta[1:] = smooth[1:] - smooth[:-1]
    score = np.linalg.norm(delta[..., 3:], axis=-1).sum(-1) + cfg["torque_delta_weight"] * np.linalg.norm(delta[..., :3], axis=-1).sum(-1)
    med = np.median(score)
    thr = max(cfg["min_force_delta_threshold"], med + cfg["mad_multiplier"] * 1.4826 * np.median(np.abs(score - med)))
    events = select_events(score, thr, cfg["cooldown_steps"], cfg["warmup_steps"])

    w = np.full(len(score), cfg["base_weight"])
    for key in ("proximity", "contact"):
        nb = cfg[f"{key}_neighborhood"]
        for idx in events:
            sl = slice(max(0, idx - nb), idx + nb + 1)
            w[sl] = np.maximum(w[sl], cfg["proximity_weight"]) if key == "proximity" else cfg["contact_weight"]
    switches = np.flatnonzero(gripper[1:] != gripper[:-1]) + 1
    nb = cfg["gripper_switch_neighborhood"]
    for idx in switches:
        w[max(0, idx - nb) : idx + nb + 1] = cfg["gripper_switch_weight"]
    return w, events, switches


def init_worker(source, need_env):
    """Open the source dataset and, for weighted fits, create one environment per worker.

    Args:
        source (str): Original dataset path with states and model files.
        need_env (bool): Whether to create the MuJoCo environment.

    Returns:
        None: Nothing.
    """
    WORKER["source"] = h5py.File(source, "r")["data"]
    if need_env:
        keys = demo_keys(WORKER["source"])
        WORKER["env"] = make_env(json.loads(WORKER["source"].attrs["env_args"]), WORKER["source"][f"{keys[0]}/obs"].keys())


def read_wrench(name, cfg):
    """Replay stored states and read cfrc_ext of gripper and hand bodies after each state.

    Args:
        name (str): Demo name.
        cfg (dict): Weight settings with body name patterns.

    Returns:
        np.ndarray: Wrenches, shape (T, B, 6).
    """
    env, demo = WORKER["env"], WORKER["source"][name]
    load_demo_model(env, demo)
    sim = env.env.sim
    names = [sim.model.body_id2name(i) for i in range(sim.model.nbody)]
    ids = [
        i
        for i, nm in enumerate(names)
        if not any(p in nm.lower() for p in cfg["exclude_body_name_patterns"]) and any(p in nm.lower() for p in cfg["body_name_patterns"])
    ]
    states = demo["states"][:]
    out = np.zeros((len(states), len(ids), 6))
    for t, s in enumerate(states):
        env.reset_to({"states": s})
        out[t] = env.env.sim.data.cfrc_ext[ids]
    return out


def fit_demo_job(job):
    """Fit one demo for all requested strides and weight variants.

    Args:
        job (tuple): Actions path, q0-start actions path, demo name, strides, variants, max_nfev.

    Returns:
        tuple: Demo name and dict (variant, stride) -> fit result dict.
    """
    actions_path, q0_path, name, strides, variants, max_nfev = job
    with h5py.File(actions_path, "r") as f:
        actions = f[f"data/{name}/actions"][:].astype(np.float64)
    with h5py.File(q0_path, "r") as f:
        start_pose = actions_to_poses(f[f"data/{name}/actions"][:1].astype(np.float64))[0]
    n = len(actions)
    poses = actions_to_poses(actions)
    grip = actions[:, 6]
    duration = CONTROL_DT * n

    weights = {"unw": (np.ones(n), np.zeros(0, int), np.zeros(0, int))}
    if "wt" in variants:
        weights["wt"] = contact_weights(read_wrench(name, WEIGHT_CFG), grip, WEIGHT_CFG)

    out = {}
    for variant in variants:
        w, events, switches = weights[variant]
        for stride in strides:
            t0 = time.perf_counter()
            pad = (-n) % stride
            poses_p = np.concatenate([poses, np.repeat(poses[-1:], pad, axis=0)])
            # Padded hold steps get base_weight, as terminal_point_weight in LieSpline-DP.
            w_p = np.concatenate([w, np.full(pad, WEIGHT_CFG["base_weight"])])
            ctrl, phase, nfev = fit_spline(poses_p, start_pose, stride, w_p, max_nfev)
            elapsed = time.perf_counter() - t0

            _, cum = cumulative_basis(phase[:n], len(ctrl))
            T_hat = eval_spline(ctrl, phase[:n], cum)
            decoded = np.concatenate([T_hat[:, :3, 3], Rotation.from_matrix(T_hat[:, :3, :3]).as_rotvec(), grip[:, None]], axis=1)
            pos_err = np.linalg.norm(T_hat[:, :3, 3] - poses[:, :3, 3], axis=1)
            rot_err = Rotation.from_matrix(np.swapaxes(T_hat[:, :3, :3], 1, 2) @ poses[:, :3, :3]).magnitude()
            n_ctrl = len(ctrl)
            n_free = n_ctrl - 2 * DEGREE
            out[(variant, stride)] = {
                "actions": decoded,
                "control_poses": ctrl,
                "phase": phase,
                "weights": w,
                "diag": {
                    "n_steps": int(n),
                    "duration_s": float(duration),
                    "k_seg": int(n_ctrl - DEGREE),
                    "n_ctrl": int(n_ctrl),
                    "n_free_ctrl": int(n_free),
                    "seg_per_s": float((n_ctrl - DEGREE) / duration),
                    "pose_time_scalars_per_s": float(6 * n_free / duration),
                    "total_ctrl_scalars_per_s": float(6 * n_ctrl / duration),
                    "pos_rms_m": float(np.sqrt(np.mean(pos_err**2))),
                    "rot_rms_rad": float(np.sqrt(np.mean(rot_err**2))),
                    "pos_max_m": float(pos_err.max()),
                    "rot_max_rad": float(rot_err.max()),
                    "start_err_m": float(np.linalg.norm(eval_spline(ctrl, np.array([3.0]), cumulative_basis(np.array([3.0]), n_ctrl)[1])[0, :3, 3] - start_pose[:3, 3])),
                    "n_contact_events": int(len(events)),
                    "n_grip_events": int(len(switches)),
                    "nfev": nfev,
                    "seconds": float(elapsed),
                },
            }
    return name, out


def self_check(seed=0):
    """Check se3 Exp/Log round trips and that a random spline passes through Q_0 at phase p.

    Args:
        seed (int): RNG seed.

    Returns:
        tuple: Max round-trip error and max start-pose error (floats).
    """
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=(500, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    # Angles stay below pi, where Log is the inverse of Exp.
    xi = np.concatenate([rng.normal(size=(500, 3)), axis * rng.uniform(0, 3.0, size=(500, 1))], axis=1)
    xi[:5, 3:] *= 1e-8
    rt = float(np.abs(se3_log(se3_exp(xi)) - xi).max())
    ctrl = se3_exp(0.3 * rng.normal(size=(12, 6)))
    ctrl[:DEGREE] = ctrl[0]
    _, cum = cumulative_basis(np.array([3.0]), len(ctrl))
    st = float(np.abs(eval_spline(ctrl, np.array([3.0]), cum)[0] - ctrl[0]).max())
    if rt > 1e-12 or st > 1e-12:
        raise RuntimeError(f"self-check failed: round trip {rt:.2e}, start {st:.2e}")
    return rt, st


def main():
    """Fit all demos for each stride and weight variant and save HDF5 files and a summary JSON.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, default=root / "low_dim_abs.hdf5")
    parser.add_argument("--q0", type=Path, default=root / "low_dim_abs_q0start.hdf5", help="actions[0] holds the measured start pose")
    parser.add_argument("--source", type=Path, default=root / "low_dim_v15.hdf5", help="States and models for cfrc_ext replay")
    parser.add_argument("--demos", nargs="+", default=["all"])
    parser.add_argument("--strides", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--variants", nargs="+", default=["unw", "wt"], choices=["unw", "wt"])
    parser.add_argument("--max-nfev", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=root / "liespline_fits")
    parser.add_argument("--summary", type=Path, default=Path("docs/tool_hang/exp1_bsp/liespline_fits_summary.json"))
    args = parser.parse_args()

    rt, st = self_check()
    print(f"Self-check passed: Exp/Log round trip {rt:.1e}, start pose {st:.1e}")

    with h5py.File(args.actions, "r") as f:
        demos = demo_keys(f["data"]) if args.demos == ["all"] else args.demos
        env_args = f["data"].attrs["env_args"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    jobs = [(str(args.actions), str(args.q0), name, args.strides, args.variants, args.max_nfev) for name in demos]
    t_all = time.perf_counter()
    results = {}
    with Pool(args.workers, initializer=init_worker, initargs=(str(args.source), "wt" in args.variants)) as pool:
        for i, (name, res) in enumerate(pool.imap_unordered(fit_demo_job, jobs), 1):
            results[name] = res
            if i % 20 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] elapsed {time.perf_counter() - t_all:.1f} s", flush=True)

    summary = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "weight_cfg": WEIGHT_CFG, "fits": {}}
    for variant in args.variants:
        for stride in args.strides:
            tag = f"{variant}_s{stride}"
            out_path = args.out_dir / f"liespline_{tag}.hdf5"
            tmp_path = out_path.with_name(out_path.name + ".tmp")
            diags = {}
            with h5py.File(tmp_path, "w") as g:
                data_grp = g.create_group("data")
                data_grp.attrs["env_args"] = env_args
                meta = {"variant": variant, "stride": stride, "degree": DEGREE, "start_offset": 0, "pad_terminal": True, "max_nfev": args.max_nfev}
                if variant == "wt":
                    meta["weight_cfg"] = WEIGHT_CFG
                data_grp.attrs["liespline"] = json.dumps(meta)
                for name in demos:
                    item = results[name][(variant, stride)]
                    grp = data_grp.create_group(name)
                    grp.create_dataset("actions", data=item["actions"])
                    ls = grp.create_group("liespline")
                    ls.create_dataset("control_poses", data=item["control_poses"])
                    ls.create_dataset("phase", data=item["phase"])
                    if variant == "wt":
                        ls.create_dataset("weights", data=item["weights"])
                    ls.attrs["diagnostics"] = json.dumps(item["diag"])
                    diags[name] = item["diag"]
            os.replace(tmp_path, out_path)
            summary["fits"][tag] = {"path": str(out_path), "demos": diags}
            d = list(diags.values())
            print(
                f"LieSpline-{variant} S={stride} | seg/s med {np.median([x['seg_per_s'] for x in d]):.2f} | "
                f"free pose scal/s med {np.median([x['pose_time_scalars_per_s'] for x in d]):.1f} "
                f"(all ctrl {np.median([x['total_ctrl_scalars_per_s'] for x in d]):.1f}) | "
                f"RMS {1000 * np.median([x['pos_rms_m'] for x in d]):.2f} mm, {np.degrees(np.median([x['rot_rms_rad'] for x in d])):.2f} deg | "
                f"max {1000 * max(x['pos_max_m'] for x in d):.1f} mm | events med {np.median([x['n_contact_events'] for x in d]):.0f}"
            )

    args.summary.write_text(json.dumps(summary, indent=1))
    print(f"Wrote summary to {args.summary}")


if __name__ == "__main__":
    main()
