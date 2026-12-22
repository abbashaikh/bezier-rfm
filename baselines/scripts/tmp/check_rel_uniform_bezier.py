"""Dataset and math checks of the relative-pose uniform 0.15 s Bézier tokens (docs/tool_hang/tmp/relative_baselines_plan.md
§4 Step 2): fit file completeness, gripper outliers, reference pose vs MuJoCo, frame and normalization round trip, decode
equivariance, exact-velocity ODE recovery and prior balance.

Run from the repo root:
    uv run python baselines/scripts/tmp/check_rel_uniform_bezier.py --plot docs/tool_hang/tmp/rel_ub_tokens.png
    uv run python baselines/scripts/tmp/check_rel_uniform_bezier.py --demos 0 17 153 --skip-env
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
from scipy.stats import chi, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rel_common as rc
from baselines.chunk_rfm import flow as chunk
from baselines.uniform_bezier import loader as ub
from bezier_rfm.manifolds import pose
from check_rel_nonuniform_bezier import env_ref_errors, report, rot_err

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
TOKEN_NAMES = ["H2[-1]", "q0", "H1[0]", "q1", "H1[1]", "q2", "H1[2]", "q3", "H1[3]"]


def oracle_model(x1, rot_scale):
    """Build the exact velocity field toward fixed targets, with the rotation part divided by rot_scale.

    Args:
        x1 (chunk.ChunkState): Target tokens.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        callable: model(tokens (n, T_P, 10), obs, t (n,)) -> velocities (n, T_P, 7).
    """
    def model(tok, obs, t):
        # chunk.encode stores the first two columns of R row by row: [R00, R01, R10, R11, R20, R21].
        c1, c2 = tok[..., 3:9:2], tok[..., 4:9:2]
        rot = jnp.stack([c1, c2, jnp.cross(c1, c2)], -1)
        v, w = pose.log(tok[..., :3], rot, x1.pos, x1.rot)
        u = jnp.concatenate([v, w / rot_scale, (x1.grip - tok[..., 9])[..., None]], -1)
        return u / (1.0 - t)[:, None, None]

    return model


def plot(wn, x0, stats, path):
    """Plot per-token histograms of the normalized relative positions, rotation angles and gripper tokens over the prior.

    Args:
        wn (dict): Normalized windows from rc.normalize_rel_chunk.
        x0 (chunk.ChunkState): Prior draws, one per window.
        stats (rc.RelChunkStats): Scales.
        path (Path): Output PNG.
    """
    s_r = float(stats.rot_scale)
    shape = wn["grip"].shape
    ang = Rotation.from_matrix(wn["rot"].reshape(-1, 3, 3).astype(np.float64)).magnitude().reshape(shape) / s_r
    ang0 = Rotation.from_matrix(np.asarray(x0.rot, np.float64).reshape(-1, 3, 3)).magnitude().reshape(shape) / s_r
    rows = [("x / s_p", wn["pos"][..., 0], np.linspace(-5, 5, 81), norm.pdf),
            ("y / s_p", wn["pos"][..., 1], np.linspace(-5, 5, 81), norm.pdf),
            ("z / s_p", wn["pos"][..., 2], np.linspace(-5, 5, 81), norm.pdf),
            ("theta / s_r", ang, np.linspace(0, 7, 71), lambda x: chi.pdf(x, 3)),
            ("grip", wn["grip"], np.linspace(-3, 3, 61), norm.pdf)]
    fig, ax = plt.subplots(len(rows), ub.T_P, figsize=(2.6 * ub.T_P, 2.4 * len(rows)), sharey="row")
    for i, (name, data, bins, pdf) in enumerate(rows):
        for k in range(ub.T_P):
            d = data[:, k]
            a = ax[i, k]
            a.hist(np.clip(d, bins[0], bins[-1]), bins=bins, density=True, color="C0", alpha=0.7)
            a.plot(bins, pdf(bins), "k-", lw=1, label="prior")
            if i == 3:
                a.hist(ang0[:, k], bins=bins, density=True, histtype="step", color="C1", label="prior draws")
            out = np.mean((d < bins[0]) | (d > bins[-1]))
            a.set_title(f"{TOKEN_NAMES[k]}: std {d.std():.2f}" + (f", {100 * out:.1f}% clipped" if out else ""), fontsize=8)
            if k == 0:
                a.set_ylabel(name)
    ax[0, 0].legend(fontsize=7)
    ax[3, 0].legend(fontsize=7)
    fig.suptitle(f"uniform-Bézier relative tokens, normalized: s_p = {np.round(1e3 * np.asarray(stats.pos_scale), 1)} mm, "
                 f"s_r = {np.degrees(s_r):.2f} deg (blue data, black prior density)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tool_hang_uniform_bezier_rel.json")
    ap.add_argument("--fits-dir", type=Path, help="override the config's fits_dir")
    ap.add_argument("--demos", type=int, nargs="*", help="demo indices (default: every demo of the data file)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--env-demo", type=int, default=0, help="demo replayed for the reference-pose check")
    ap.add_argument("--env-steps", type=int, default=50)
    ap.add_argument("--skip-env", action="store_true", help="skip the MuJoCo reference-pose check")
    ap.add_argument("--source", type=Path, default=ROOT / "low_dim_v15.hdf5", help="demos with the MuJoCo models")
    ap.add_argument("--demos-file", type=Path, default=ROOT / "low_dim_abs.hdf5", help="env_args and absolute actions")
    ap.add_argument("--plot", type=Path, help="optional output PNG of the token histograms")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    fits_dir = args.fits_dir or Path(cfg["fits_dir"])
    with h5py.File(cfg["data"], "r") as f:
        n_demos = len(f["data"])
    demo_ids = args.demos or list(range(n_demos))
    oks = []

    # 1. Every demo has its 3 grid fits (load_fits also checks h and t0 of each file).
    missing, bad = [], []
    for i in demo_ids:
        for g in range(ub.GRIDS):
            p = fits_dir / f"demo_{i}_g{g}.hdf5"
            if not p.exists():
                missing.append(p.stem)
                continue
            with h5py.File(p, "r") as f:
                if not np.allclose(f["h"][()], ub.H) or not np.isclose(f.attrs["t0"], 0.05 * g):
                    bad.append(p.stem)
    n_files = ub.GRIDS * len(demo_ids)
    oks.append(report("files", not missing and not bad, f"{n_files - len(missing) - len(bad)}/{n_files} present and uniform"
                      + (f"; missing {missing[:10]}{' ...' if len(missing) > 10 else ''}" if missing else "")
                      + (f"; not a uniform {ub.H} s grid {bad[:10]}{' ...' if len(bad) > 10 else ''}" if bad else "")))
    if missing or bad:
        print(f"{sum(oks)}/{len(oks)} checks passed (stopped: missing or wrong fit files)")
        sys.exit(1)
    fits = ub.load_fits(fits_dir, demo_ids)

    # 2. Reference pose from the obs equals the MuJoCo grip-site pose (OSC_POSE action frame).
    if not args.skip_env:
        e_p, e_r = env_ref_errors(args.env_demo, args.env_steps, args.source, args.demos_file)
        oks.append(report("ref_pose", max(e_p, e_r) < args.tol,
                          f"demo_{args.env_demo} reset + {args.env_steps} steps: pos {e_p:.2e} m, rot {e_r:.2e} rad"))

    obs = ub.load_obs(cfg["data"], demo_ids)
    w_abs = ub.make_windows(obs, fits, demo_ids)
    w = rc.to_relative(w_abs)
    stats = rc.fit_rel_chunk_stats(obs, w)
    wn = rc.normalize_rel_chunk(w, stats)
    n = len(w["t"])
    print(f"{n} windows from {len(demo_ids)} demos", flush=True)

    # 3. Gripper outliers in the fits and the windows (unregularized fits blow up; reported, gated on |g| > 10).
    g_fit = max(np.abs(f["grip_g"]).max() for grids in fits for f in grids)
    big_g_fit = max(np.abs(f["grip_G"]).max() for grids in fits for f in grids)
    gw = np.abs(w["grip"]).max(1)
    n2, n10 = int((gw > 2).sum()), int((gw > 10).sum())
    oks.append(report("grip_outliers", n10 == 0, f"max |grip_g| {g_fit:.3f}, max |grip_G| {big_g_fit:.3f}; windows with "
                      f"|g| > 2: {n2}, |g| > 10: {n10} of {n}"))

    # 4. World -> relative -> normalize -> unnormalize -> world.
    pos_scale = np.asarray(stats.pos_scale, np.float64)
    p_back, r_back = rc.to_world_poses(wn["pos"].astype(np.float64) * pos_scale, wn["rot"].astype(np.float64),
                                       w["ref_pos"], w["ref_rot"])
    e_p, e_r = np.abs(p_back - w_abs["pos"]).max(), rot_err(r_back, w_abs["rot"]).max()
    oks.append(report("round_trip", max(e_p, e_r) < args.tol, f"pos {e_p:.2e} m, rot {e_r:.2e} rad"))

    # 5. The evaluator's path (decode normalized relative tokens, scale, map to world) equals the world-frame decode.
    p_w, r_w = (np.asarray(a) for a in ub.decode_steps(jnp.asarray(w_abs["pos"]), jnp.asarray(w_abs["rot"])))
    p_r, r_r = (np.asarray(a) for a in ub.decode_steps(jnp.asarray(w["pos"] / pos_scale), jnp.asarray(w["rot"])))
    p_r, r_r = rc.to_world_poses(p_r * pos_scale, r_r, w["ref_pos"], w["ref_rot"])
    e_p, e_r = np.abs(p_r - p_w).max(), rot_err(r_r, r_w).max()
    oks.append(report("equivariance", max(e_p, e_r) < args.tol, f"{n} windows x {ub.T_P} steps, pos {e_p:.2e} m, rot {e_r:.2e} rad"))

    # 6. Exact-velocity ODE: sampling with the oracle field recovers the targets.
    s_r = float(stats.rot_scale)
    x1_all = chunk.ChunkState(jnp.asarray(w["pos"] / pos_scale), jnp.asarray(w["rot"]), jnp.asarray(w["grip"]))
    rows = np.random.default_rng(0).choice(n, min(n, 1024), replace=False)
    x1 = chunk.ChunkState(*(a[rows] for a in x1_all))
    x0 = rc.sample_prior_chunk(jax.random.PRNGKey(0), len(rows), ub.T_P, s_r)
    xs = rc.sample_chunk(oracle_model(x1, s_r), x0, jnp.asarray(wn["obs"][rows]), 10, s_r)
    e_ode = max(float(jnp.abs(xs.pos - x1.pos).max()), float(rot_err(xs.rot, x1.rot).max()),
                float(jnp.abs(xs.grip - x1.grip).max()))
    oks.append(report("ode_oracle", e_ode < 1e-5, f"{len(rows)} windows, nfe 10, max error {e_ode:.2e}"))

    # 7. Prior balance: MSE of a zero-velocity model per term, and no prior-to-target angle near pi.
    x0 = rc.sample_prior_chunk(jax.random.PRNGKey(1), n, ub.T_P, s_r)
    t = jax.random.uniform(jax.random.PRNGKey(2), (n,))
    zero = lambda tok, o, tt: jnp.zeros(tok.shape[:2] + (7,))
    terms, theta = rc.loss_chunk(zero, x0, x1_all, t, jnp.asarray(wn["obs"]), s_r)
    terms, theta = np.asarray(terms).mean(0), np.asarray(theta)
    near_pi = float(np.mean(theta > np.pi - 1e-2))
    oks.append(report("prior_balance", bool(np.all((terms >= 0.5) & (terms <= 3.0))) and near_pi == 0.0,
                      "zero-model MSE " + " ".join(f"{k} {x:.3f}" for k, x in zip(chunk.TERMS, terms))
                      + f", max theta {np.degrees(theta.max()):.1f} deg, frac near pi {near_pi}"))

    print(f"pos_scale {np.round(1e3 * pos_scale, 2)} mm, rot_scale {np.degrees(s_r):.3f} deg, obs_scale {float(stats.obs_scale):.4f}")
    pa = np.abs(w["pos"].reshape(-1, 3))
    print(f"relative |pos| p50 {np.round(1e3 * np.median(pa, 0), 2)} mm, p99 {np.round(1e3 * np.percentile(pa, 99, 0), 2)} mm, "
          f"max {np.round(1e3 * pa.max(0), 2)} mm; theta p50 "
          f"{np.degrees(np.median(Rotation.from_matrix(w['rot'].reshape(-1, 3, 3)).magnitude())):.2f} deg")
    if args.plot:
        plot(wn, x0, stats, args.plot)
    print(f"{sum(oks)}/{len(oks)} checks passed")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    # float64 on CPU, so the equivariance and ODE gates measure the math, not float32 rounding.
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)
    main()
