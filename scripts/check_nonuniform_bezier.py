"""H56 Stage 1 checks: non-uniform Bézier windows, reflection, tau, normalization and decode
(docs/tool_hang/nonuniform_bezier_rfm_impl.md §2.4).

Run from the repo root:
    uv run python scripts/check_nonuniform_bezier.py                                   # all 200 demos (remote PC)
    uv run python scripts/check_nonuniform_bezier.py --demos 0 1 17                    # a subset (count and split checks skipped)
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets.uniform_bezier_loader import load_obs
from bezier_rfm.datasets.window_loader import val_demos
from bezier_rfm.fitting import gripper
from bezier_rfm.flow_matching import chunk

N_WINDOWS, VAL = 95762, [17, 87, 130, 153]
TOKEN_NAMES = ["H2[-1]", "q0", "H1[0]", "q1", "H1[1]", "q2", "H1[2]", "q3", "H1[3]", "q4"]


def report(name, ok, detail):
    """Print one PASS/FAIL line.

    Args:
        name (str): Check name.
        ok (bool): Result.
        detail (str): Measured values.

    Returns:
        bool: ok.
    """
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    return bool(ok)


def chained_steps(w, tau):
    """Replay the receding execution on the ground-truth windows: call at step 0, then after each call's steps.

    Args:
        w (dict): Windows from make_windows.
        tau (np.ndarray): tau in s of every window, shape (N, T_P).

    Returns:
        np.ndarray: Executed steps of every call, shape (calls,).
    """
    _, _, n, _ = nb.plan_steps(tau)
    out = []
    for d in np.unique(w["demo"]):
        rows = np.flatnonzero(w["demo"] == d)
        s = 0
        while s < len(rows):
            out.append(n[rows[s]])
            s += n[rows[s]]
    return np.array(out)


def plot(w, steps, h, path):
    """Plot tau per token, executed steps per call and the window durations.

    Args:
        w (dict): Windows from make_windows.
        steps (np.ndarray): Executed steps per call, shape (calls,).
        h (np.ndarray): Ground-truth durations of every window, shape (N, K).
        path (Path): Output PNG.
    """
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].boxplot(w["tau"], whis=(1, 99), showfliers=False)
    ax[0].set_xticks(range(1, len(TOKEN_NAMES) + 1), TOKEN_NAMES, rotation=45)
    ax[0].axhline(0.0, color="k", lw=0.5)
    ax[0].set_ylabel("tau (s), whiskers p1-p99")
    ax[0].set_title("tau per token")
    ax[1].hist(steps, bins=np.arange(0.5, nb.MAX_STEPS + 1.5))
    ax[1].set_xlabel("executed steps per call")
    ax[1].set_title(f"m = {nb.M}: mean {steps.mean():.2f}, median {np.median(steps):.0f}, {len(steps)} calls")
    for k in range(nb.K):
        ax[2].hist(h[:, k], bins=np.linspace(0.0, 0.8, 81), histtype="step", label=f"h_{k}")
    ax[2].set_xlabel("duration (s)")
    ax[2].set_title("window durations")
    ax[2].legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_nonuniform_bezier.json")
    ap.add_argument("--fits-dir", type=Path, help="override the config's fits_dir")
    ap.add_argument("--demos", type=int, nargs="*", help="demo indices (default: all 200)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--n-sample", type=int, default=2000, help="windows for the token-by-token check")
    ap.add_argument("--plot", type=Path, default=Path("docs/tool_hang/h56/stage1_timing.png"))
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    fits_dir = args.fits_dir or Path(cfg["fits_dir"])
    with h5py.File(cfg["data"], "r") as f:
        n_all = len(f["data"])
    demo_ids = args.demos if args.demos else list(range(n_all))

    obs = load_obs(cfg["data"], demo_ids)
    fits = nb.load_fits(fits_dir, demo_ids)
    w = nb.make_windows(obs, fits, demo_ids)
    stats = nb.fit_stats(obs, w)
    wn = nb.normalize(w, stats)
    oks = []

    # 1. Window count and validation split (full set only).
    if len(demo_ids) == n_all:
        val = val_demos(n_all, cfg["val_ratio"], cfg["split_seed"])
        oks.append(report("count_split", len(w["t"]) == N_WINDOWS and val.tolist() == VAL,
                          f"{len(w['t'])} windows (expected {N_WINDOWS}), val {val.tolist()} (expected {VAL})"))
    else:
        exp = sum(len(o) - 1 for o in obs)
        oks.append(report("count_subset", len(w["t"]) == exp, f"{len(w['t'])} windows, expected L - 1 summed = {exp}"))

    # 2. Normalized ranges and the tau round trip.
    lim = 1.0 + 1e-6
    p_max, o_max = np.abs(wn["pos"]).max(), np.abs(wn["obs"]).max()
    e_tau = np.abs(nb.unnormalize_tau(wn["tau"], stats) - w["tau"]).max()
    oks.append(report("ranges", p_max <= lim and o_max <= lim and e_tau < args.tol,
                      f"max |pos| {p_max:.7f}, max |obs| {o_max:.7f}, tau round trip {e_tau:.2e} s, "
                      f"normalized tau in [{wn['tau'].min():.2f}, {wn['tau'].max():.2f}]"))

    # 3. Rotations on SO(3).
    r = wn["rot"].astype(np.float64)
    orth = np.abs(np.swapaxes(r, -1, -2) @ r - np.eye(3)).max()
    det = np.abs(np.linalg.det(r) - 1.0).max()
    oks.append(report("so3", orth < 1e-5 and det < 1e-5, f"max |R^T R - I| {orth:.2e}, max |det - 1| {det:.2e}"))

    # 4. Token 0 is the rho_0 reflection of token 2 across token 1, with rho_0 = h_{-1} / h_0 read from the token times.
    tau = w["tau"]
    rho = (tau[:, 1] - tau[:, 0]) / (tau[:, 2] - tau[:, 1])
    q_r, h_r = Rotation.from_matrix(w["rot"][:, 1]), Rotation.from_matrix(w["rot"][:, 2])
    h2_r = (q_r * Rotation.from_rotvec(-rho[:, None] * (q_r.inv() * h_r).as_rotvec())).as_matrix()
    e_p = np.abs(w["pos"][:, 0] - (w["pos"][:, 1] - rho[:, None] * (w["pos"][:, 2] - w["pos"][:, 1]))).max()
    e_r = np.abs(w["rot"][:, 0] - h2_r).max()
    e_g = np.abs(w["grip"][:, 0] - (w["grip"][:, 1] - rho * (w["grip"][:, 2] - w["grip"][:, 1]))).max()
    t0 = w["t"] == 0
    e_0 = max(np.abs(w["pos"][t0, 0] - w["pos"][t0, 1]).max(), np.abs(w["rot"][t0, 0] - w["rot"][t0, 1]).max(),
              np.abs(w["grip"][t0, 0] - w["grip"][t0, 1]).max())
    oks.append(report("reflection", max(e_p, e_r, e_g, e_0) < args.tol,
                      f"pos {e_p:.2e}, rot {e_r:.2e}, grip {e_g:.2e}, t = 0 token0 == q[0] {e_0:.2e}"))

    # 5. Tokens 1..9 equal the stored controls at knots j .. j + 4 (sampled windows); tau order and handle times (all).
    rows = np.random.default_rng(0).choice(len(w["t"]), min(args.n_sample, len(w["t"])), replace=False)
    pos_of = {d: k for k, d in enumerate(demo_ids)}
    err = e_ht = 0.0
    for n in rows:
        fit = fits[pos_of[int(w["demo"][n])]]
        t_knot = np.r_[0.0, np.cumsum(fit["h"])]
        t_now = nb.DT * int(w["t"][n])
        j = int(np.searchsorted(t_knot, t_now + 1e-9, side="right") - 1)
        for i in range(nb.K + 1):
            for tok, kq in ((w["pos"], "q_pos"), (w["rot"], "q_rot"), (w["grip"], "grip_g")):
                err = max(err, np.abs(tok[n, 1 + 2 * i] - fit[kq][j + i]).max())
            err = max(err, abs(tau[n, 1 + 2 * i] - (t_knot[j + i] - t_now)))
        for i in range(nb.K):
            for tok, kh in ((w["pos"], "H_pos"), (w["rot"], "H_rot"), (w["grip"], "grip_G")):
                err = max(err, np.abs(tok[n, 2 + 2 * i] - fit[kh][j + i]).max())
            e_ht = max(e_ht, abs(tau[n, 2 + 2 * i] - tau[n, 1 + 2 * i] - fit["h"][j + i] / 3.0))
    order = (tau[:, 1] <= 1e-9).all() and (tau[:, 3] > 0).all() and (np.diff(tau[:, nb.KNOTS], axis=1) > 0).all()
    oks.append(report("tokens", err < args.tol and e_ht < args.tol and order,
                      f"{len(rows)} windows, max error {err:.2e}, handle time {e_ht:.2e} s; "
                      f"tau(q0) <= 0 < tau(q1) and increasing knots: {order}"))

    # 6. Decoding normalized windows gives the fit files' decoded actions (pose) and gripper spline on rows t + 1 .. t + n.
    tau0, h, n_steps, _ = nb.plan_steps(nb.unnormalize_tau(wn["tau"], stats))
    e_pos = e_rot = e_grip = 0.0
    n_cmp = 0
    for d in demo_ids:
        with h5py.File(fits_dir / f"demo_{d}_g0.hdf5", "r") as f:
            actions, first, n_real = f["actions"][()], int(f.attrs["first_action"]), int(f.attrs["n_real"])
        fit = fits[pos_of[d]]
        sel = np.flatnonzero((w["demo"] == d) & (w["t"] + n_steps <= n_real))
        if not len(sel):
            continue
        p, rr = nb.decode_steps(jnp.asarray(wn["pos"][sel]), jnp.asarray(wn["rot"][sel]), h[sel], tau0[sel])
        act = chunk.to_actions(chunk.ChunkState(p, rr, np.zeros(p.shape[:2])), stats)
        g = nb.decode_grip(wn["grip"][sel], h[sel], tau0[sel])
        for k, n in enumerate(sel):
            m, t = n_steps[n], int(w["t"][n])
            ref = actions[t + 1 - first: t + 1 + m - first]
            e_pos = max(e_pos, np.abs(act[k, :m, :3] - ref[:, :3]).max())
            rel = Rotation.from_rotvec(act[k, :m, 3:6]).inv() * Rotation.from_rotvec(ref[:, 3:6])
            e_rot = max(e_rot, rel.magnitude().max())
            g_ref = gripper.decode(fit["grip_g"], fit["grip_G"], fit["h"], nb.DT * (t + 1 + np.arange(m)))
            e_grip = max(e_grip, np.abs(g[k, :m] - g_ref).max())
        n_cmp += len(sel)
    oks.append(report("decode", n_cmp > 0 and max(e_pos, e_rot, e_grip) < args.tol,
                      f"{n_cmp} windows, pos {e_pos:.2e} m, rot {e_rot:.2e} rad, grip {e_grip:.2e}"))

    steps = chained_steps(w, w["tau"])
    print(f"executed steps per call (ground truth): mean {steps.mean():.2f}, median {np.median(steps):.0f}, "
          f"<= 2: {np.mean(steps <= 2):.3f}, capped at {nb.MAX_STEPS}: {np.mean(steps == nb.MAX_STEPS):.3f}, "
          f"{len(steps) / len(demo_ids):.1f} calls per demo")
    print("tau std per token (s): " + " ".join(f"{s:.3f}" for s in np.asarray(stats.tau_std)))
    plot(w, steps, h, args.plot)
    print(f"{sum(oks)}/{len(oks)} checks passed; pos range {np.asarray(stats.pos_min)} .. {np.asarray(stats.pos_max)}, "
          f"obs_scale {float(stats.obs_scale):.4f}, grip range [{w['grip'].min():.3f}, {w['grip'].max():.3f}]")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    main()
