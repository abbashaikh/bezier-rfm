"""Checks of the local tau0 = 0 non-uniform Bézier windows: token layout, reflection, tau, normalization, and that the
train/eval decode path gives the same commands as the fit-side decoder (fitting.local_windows.decode_windows).

Run from the repo root:
    uv run python scripts/check_nonuniform_bezier.py                                   # all demos in the fit directory
    uv run python scripts/check_nonuniform_bezier.py --demos 0 17                      # a subset
"""

import argparse
import json
import re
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
from bezier_rfm.datasets.demos import load_obs
from bezier_rfm.fitting.local_windows import decode_windows
from bezier_rfm.flow_matching import chunk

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


def chained_steps(w, n):
    """Replay the receding execution on the ground-truth windows: call at step 0, then after each call's steps.

    Args:
        w (dict): Windows from load_windows.
        n (np.ndarray): Executed steps of every window, shape (N,).

    Returns:
        np.ndarray: Executed steps of every call, shape (calls,).
    """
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
        w (dict): Windows from load_windows.
        steps (np.ndarray): Executed steps per call, shape (calls,).
        h (np.ndarray): Window durations, shape (N, K).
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tool_hang_local_tau0_c15.json")
    ap.add_argument("--fits-dir", type=Path, help="override the config's fits_dir")
    ap.add_argument("--demos", type=int, nargs="*", help="demo indices (default: every demo_<i>.hdf5 in the fit directory)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--plot", type=Path, help="optional output PNG of the timing plots")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    fits_dir = args.fits_dir or Path(cfg["fits_dir"])
    demo_ids = args.demos or sorted(int(re.findall(r"\d+", p.stem)[0]) for p in fits_dir.glob("demo_*.hdf5"))
    stored_h = {}
    for d in demo_ids:
        with h5py.File(fits_dir / f"demo_{d}.hdf5", "r") as f:
            stored_h[d], h_min = f["h"][()], float(f.attrs["h_min"])

    obs = load_obs(cfg["data"], demo_ids)
    # load_windows checks K, M, T_P and the window count against the demo length.
    w = nb.load_windows(fits_dir, obs, demo_ids)
    stats = nb.fit_stats(obs, w)
    wn = nb.normalize(w, stats)
    full = w["valid_mask"].all(1)
    oks = [report("count", len(w["t"]) > 0, f"{len(w['t'])} windows from {len(demo_ids)} demos, {int(full.sum())} with all tokens valid")]

    # 1. Normalized ranges and the tau and position round trips.
    lim = 1.0 + 1e-6
    v = w["valid_mask"]
    p_max, o_max = np.abs(wn["pos"][v]).max(), np.abs(wn["obs"]).max()
    e_tau = np.abs(nb.unnormalize_tau(wn["tau"], stats) - w["tau"])[v].max()
    e_pos = np.abs(nb.unnormalize_pos(wn["pos"], stats) - w["pos"])[v].max()
    oks.append(report("ranges", p_max <= lim and o_max <= lim and e_tau < args.tol and e_pos < args.tol,
                      f"max |pos| {p_max:.7f}, max |obs| {o_max:.7f}, round trips tau {e_tau:.2e} s, pos {e_pos:.2e} m"))

    # 2. Rotations on SO(3).
    r = wn["rot"][v].astype(np.float64)
    orth = np.abs(np.swapaxes(r, -1, -2) @ r - np.eye(3)).max()
    det = np.abs(np.linalg.det(r) - 1.0).max()
    oks.append(report("so3", orth < 1e-5 and det < 1e-5, f"max |R^T R - I| {orth:.2e}, max |det - 1| {det:.2e}"))

    # 3. Token times (complete windows): q0 at 0, handles a third into their segment, token 0 at -h_0 / 3, h >= h_min.
    tau = w["tau"][full]
    h = np.diff(tau[:, nb.KNOTS], axis=1)
    e_q0 = np.abs(tau[:, 1]).max()
    e_ht = max(np.abs(tau[:, nb.HANDLES] - tau[:, nb.KNOTS[:-1]] - h / 3.0).max(), np.abs(tau[:, 0] + h[:, 0] / 3.0).max())
    e_h = max(np.abs(stored_h[d] - np.diff(w["tau"][w["demo"] == d][:, nb.KNOTS], axis=1)).max() for d in demo_ids)
    oks.append(report("tau", max(e_q0, e_ht, e_h) < args.tol and h.min() >= h_min - 1e-9,
                      f"tau(q0) {e_q0:.2e} s, handle times {e_ht:.2e} s, stored h {e_h:.2e} s, min h {h.min():.3f} s (h_min {h_min})"))

    # 4. Token 0 is the rho = 1 reflection of H1[0] across q0 (tau0 = 0 windows have h_{-1} = h_0).
    pos, rot, grip = w["pos"][full], w["rot"][full], w["grip"][full]
    q_r, h_r = Rotation.from_matrix(rot[:, 1]), Rotation.from_matrix(rot[:, 2])
    e_p = np.abs(pos[:, 0] - (2 * pos[:, 1] - pos[:, 2])).max()
    e_r = np.abs(rot[:, 0] - (q_r * h_r.inv() * q_r).as_matrix()).max()
    e_g = np.abs(grip[:, 0] - (2 * grip[:, 1] - grip[:, 2])).max()
    oks.append(report("reflection", max(e_p, e_r, e_g) < args.tol, f"pos {e_p:.2e}, rot {e_r:.2e}, grip {e_g:.2e}"))

    # 5. The train/eval path (normalize, plan_steps, decode_steps, to_actions, decode_grip) equals the fit-side decoder.
    tau0, hh, n_steps, _ = nb.plan_steps(nb.unnormalize_tau(wn["tau"][full], stats))
    p, rr = nb.decode_steps(jnp.asarray(wn["pos"][full]), jnp.asarray(wn["rot"][full]), hh, tau0)
    act = chunk.to_actions(chunk.ChunkState(p, rr, np.zeros(p.shape[:2])), stats)
    g = nb.decode_grip(wn["grip"][full], hh, tau0)
    p_ref, r_ref, g_ref, n_ref = decode_windows(pos, rot, grip, tau, nb.M)
    step = np.arange(1, nb.MAX_STEPS + 1)[None] <= n_steps[:, None]
    e_dp = np.abs(act[..., :3] - p_ref)[step].max()
    e_dr = (Rotation.from_rotvec(act[step][:, 3:6]).inv() * Rotation.from_matrix(r_ref[step])).magnitude().max()
    # Gripper tokens are stored as float32 and a few windows have controls up to |g| ~ 1e4, so the error is scaled by
    # the largest token of each window.
    g_scale = np.maximum(1.0, np.abs(grip).max(1))[:, None]
    e_dg = (np.abs(g - g_ref) / g_scale)[step].max()
    oks.append(report("decode", max(e_dp, e_dr, e_dg) < args.tol and np.array_equal(n_steps, n_ref),
                      f"{int(full.sum())} windows, pos {e_dp:.2e} m, rot {e_dr:.2e} rad, grip (scaled) {e_dg:.2e}, "
                      f"steps equal: {np.array_equal(n_steps, n_ref)}"))

    _, h_all, n_all, _ = nb.plan_steps(w["tau"])
    steps = chained_steps(w, n_all)
    print(f"executed steps per call (ground truth): mean {steps.mean():.2f}, median {np.median(steps):.0f}, "
          f"<= 2: {np.mean(steps <= 2):.3f}, capped at {nb.MAX_STEPS}: {np.mean(steps == nb.MAX_STEPS):.3f}, "
          f"{len(steps) / len(demo_ids):.1f} calls per demo")
    print("tau std per token (s): " + " ".join(f"{s:.3f}" for s in np.asarray(stats.tau_std)))
    if args.plot:
        plot(w, steps, h_all, args.plot)
    print(f"{sum(oks)}/{len(oks)} checks passed; pos range {np.asarray(stats.pos_min)} .. {np.asarray(stats.pos_max)}, "
          f"obs_scale {float(stats.obs_scale):.4f}, grip range [{w['grip'].min():.3f}, {w['grip'].max():.3f}]")
    big = np.flatnonzero(np.abs(w["grip"]).max(1) > 100.0)
    if len(big):
        print("windows with a gripper token above 100: " + ", ".join(f"demo_{w['demo'][i]} t={w['t'][i]}" for i in big[:10]))
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    main()
