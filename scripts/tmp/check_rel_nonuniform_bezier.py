"""Step 1 checks of the relative-pose non-uniform Bézier tokens (docs/tool_hang/tmp/relative_pose_plan.md §4): reference
pose vs MuJoCo, frame and normalization round trip, decode equivariance, exact-velocity ODE recovery and prior balance.

Run from the repo root:
    uv run python scripts/tmp/check_rel_nonuniform_bezier.py --plot docs/tool_hang/tmp/rel_step1_tokens.png
    uv run python scripts/tmp/check_rel_nonuniform_bezier.py --demos 0 17 --skip-env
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
from scipy.stats import chi, norm

import rel_bezier as rb
from bezier_rfm.datasets import nonuniform_bezier_loader as nb
from bezier_rfm.datasets.demos import OBS_KEYS, load_obs
from bezier_rfm.fitting.local_windows import decode_windows
from bezier_rfm.flow_matching import nonuniform_bezier as nub
from bezier_rfm.manifolds import pose

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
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


def rot_err(a, b):
    """Return the angles between two sets of rotations.

    Args:
        a (np.ndarray): Rotations, shape (..., 3, 3).
        b (np.ndarray): Rotations, shape (..., 3, 3).

    Returns:
        np.ndarray: Angles in rad, shape (...,).
    """
    rel = np.swapaxes(np.asarray(a, np.float64), -1, -2) @ np.asarray(b, np.float64)
    return Rotation.from_matrix(rel.reshape(-1, 3, 3)).magnitude().reshape(rel.shape[:-2])


def env_ref_errors(demo, n_steps, source, demos_file):
    """Replay demo actions in MuJoCo and compare ref_pose_from_obs with the grip-site pose at reset and after each step.

    Args:
        demo (int): Demo index.
        n_steps (int): Replayed steps.
        source (Path): Demos with the MuJoCo models.
        demos_file (Path): Demos with env_args and absolute actions.

    Returns:
        tuple: Largest position error in m and rotation error in rad.
    """
    from bezier_rfm.datasets.robomimic import arm_controller, load_demo_model, make_env, read_result

    with h5py.File(demos_file, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        actions = f[f"data/demo_{demo}/actions"][:n_steps]
    env = make_env(env_args, OBS_KEYS)
    with h5py.File(source, "r") as f:
        load_demo_model(env, f[f"data/demo_{demo}"])
    arm_controller(env).new_update = True
    e_pos = e_rot = 0.0
    for i in range(n_steps + 1):
        if i:
            env.step(actions[i - 1])
        res = read_result(env)
        o = env.get_observation()
        p, r = rb.ref_pose_from_obs(np.concatenate([np.asarray(o[k]).reshape(-1) for k in OBS_KEYS]))
        e_pos, e_rot = max(e_pos, np.abs(p - res["pos"]).max()), max(e_rot, float(rot_err(r, res["rot"])))
    return e_pos, e_rot


def oracle_model(x1, rot_scale):
    """Build the exact velocity field toward fixed targets, with the rotation part divided by rot_scale.

    Args:
        x1 (NonUniformState): Target tokens.
        rot_scale (float): Rotation scale s_r in rad.

    Returns:
        callable: model(tokens (n, T_P, 11), obs, t (n,)) -> velocities (n, T_P, 8).
    """
    def model(tok, obs, t):
        c1, c2 = tok[..., 3:9:2], tok[..., 4:9:2]
        rot = jnp.stack([c1, c2, jnp.cross(c1, c2)], -1)
        v, w = pose.log(tok[..., :3], rot, x1.pos, x1.rot)
        u = jnp.concatenate([v, w / rot_scale, (x1.grip - tok[..., 9])[..., None], (x1.tau - tok[..., 10])[..., None]], -1)
        return u / (1.0 - t)[:, None, None]

    return model


def plot(wn, x0, valid, stats, path):
    """Plot per-token histograms of the normalized relative positions and rotation angles over the prior densities.

    Args:
        wn (dict): Normalized windows from normalize_rel.
        x0 (NonUniformState): Prior draws, one per window.
        valid (np.ndarray): Valid tokens, shape (N, T_P) bool.
        stats (RelNonUniformStats): Scales.
        path (Path): Output PNG.
    """
    s_r = float(stats.rot_scale)
    ang = Rotation.from_matrix(wn["rot"].reshape(-1, 3, 3).astype(np.float64)).magnitude().reshape(valid.shape) / s_r
    ang0 = Rotation.from_matrix(np.asarray(x0.rot, np.float64).reshape(-1, 3, 3)).magnitude().reshape(valid.shape) / s_r
    rows = [("x / s_p", wn["pos"][..., 0], np.linspace(-5, 5, 81), norm.pdf),
            ("y / s_p", wn["pos"][..., 1], np.linspace(-5, 5, 81), norm.pdf),
            ("z / s_p", wn["pos"][..., 2], np.linspace(-5, 5, 81), norm.pdf),
            ("theta / s_r", ang, np.linspace(0, 7, 71), lambda x: chi.pdf(x, 3))]
    fig, ax = plt.subplots(len(rows), nub.T_P, figsize=(2.6 * nub.T_P, 2.4 * len(rows)), sharey="row")
    for i, (name, data, bins, pdf) in enumerate(rows):
        for k in range(nub.T_P):
            d = data[valid[:, k], k]
            a = ax[i, k]
            a.hist(np.clip(d, bins[0], bins[-1]), bins=bins, density=True, color="C0", alpha=0.7)
            a.plot(bins, pdf(bins), "k-", lw=1, label="prior")
            if i == 3:
                a.hist(ang0[valid[:, k], k], bins=bins, density=True, histtype="step", color="C1", label="prior draws")
            out = np.mean((d < bins[0]) | (d > bins[-1]))
            a.set_title(f"{TOKEN_NAMES[k]}: std {d.std():.2f}" + (f", {100 * out:.1f}% clipped" if out else ""), fontsize=8)
            if k == 0:
                a.set_ylabel(name)
    ax[0, 0].legend(fontsize=7)
    ax[3, 0].legend(fontsize=7)
    fig.suptitle(f"relative tokens, normalized: s_p = {1e3 * np.asarray(stats.pos_scale)} mm, s_r = {np.degrees(s_r):.2f} deg "
                 f"(blue data, black prior density)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tool_hang_local_tau0_c15_lowtau_rel.json")
    ap.add_argument("--fits-dir", type=Path, help="override the config's fits_dir")
    ap.add_argument("--demos", type=int, nargs="*", help="demo indices (default: every demo_<i>.hdf5 in the fit directory)")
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
    demo_ids = args.demos or sorted(int(re.findall(r"\d+", p.stem)[0]) for p in fits_dir.glob("demo_*.hdf5"))
    oks = []

    # 1. Reference pose from the obs equals the MuJoCo grip-site pose (OSC_POSE action frame).
    if not args.skip_env:
        e_p, e_r = env_ref_errors(args.env_demo, args.env_steps, args.source, args.demos_file)
        oks.append(report("ref_pose", max(e_p, e_r) < args.tol,
                          f"demo_{args.env_demo} reset + {args.env_steps} steps: pos {e_p:.2e} m, rot {e_r:.2e} rad"))

    obs = load_obs(cfg["data"], demo_ids)
    w_abs = nb.load_windows(fits_dir, obs, demo_ids)
    w = rb.load_rel_windows(fits_dir, obs, demo_ids)
    stats = rb.fit_rel_stats(obs, w)
    wn = rb.normalize_rel(w, stats)
    v = w["valid_mask"]
    full = v.all(1)
    print(f"{len(w['t'])} windows from {len(demo_ids)} demos {demo_ids}, {int(full.sum())} with all tokens valid", flush=True)

    # 2. World -> relative -> normalize -> unnormalize -> world.
    p_back, r_back = rb.to_world_poses(rb.unnormalize_rel_pos(wn["pos"], stats), wn["rot"].astype(np.float64),
                                       w["ref_pos"], w["ref_rot"])
    e_p = np.abs(p_back - w_abs["pos"])[v].max()
    e_r = rot_err(r_back, w_abs["rot"])[v].max()
    oks.append(report("round_trip", max(e_p, e_r) < args.tol, f"pos {e_p:.2e} m, rot {e_r:.2e} rad"))

    # 3. Decoding relative tokens and mapping the ticks to world equals the world-frame fit decoder.
    ref_p, ref_r = w["ref_pos"][full], w["ref_rot"][full]
    p_w, r_w, g_w, n_w = decode_windows(w_abs["pos"][full], w_abs["rot"][full], w_abs["grip"][full], w_abs["tau"][full], nb.M)
    p_r, r_r, g_r, n_r = decode_windows(w["pos"][full], w["rot"][full], w["grip"][full], w["tau"][full], nb.M)
    p_r, r_r = rb.to_world_poses(p_r, r_r, ref_p, ref_r)
    step = np.arange(1, nb.MAX_STEPS + 1)[None] <= n_w[:, None]
    e_p = np.abs(p_r - p_w)[step].max()
    e_r = rot_err(r_r, r_w)[step].max()
    oks.append(report("equivariance", max(e_p, e_r) < args.tol and np.array_equal(n_w, n_r),
                      f"{int(full.sum())} windows, pos {e_p:.2e} m, rot {e_r:.2e} rad, steps equal {np.array_equal(n_w, n_r)}"))

    # 4. Exact-velocity ODE: sample with the oracle field recovers the targets.
    s_r = float(stats.rot_scale)
    rows = np.flatnonzero(full)[:1024]
    x1 = nub.NonUniformState(*(jnp.asarray(wn[k][rows]) for k in ("pos", "rot", "grip", "tau")))
    x0 = rb.sample_prior(jax.random.PRNGKey(0), len(rows), s_r)
    xs = rb.sample(oracle_model(x1, s_r), x0, jnp.asarray(wn["obs"][rows]), 10, s_r)
    e_ode = max(float(jnp.abs(xs.pos - x1.pos).max()), float(rot_err(xs.rot, x1.rot).max()),
                float(jnp.abs(xs.grip - x1.grip).max()), float(jnp.abs(xs.tau - x1.tau).max()))
    oks.append(report("ode_oracle", e_ode < 1e-5, f"{len(rows)} windows, nfe 10, max error {e_ode:.2e}"))

    # 5. Prior balance: MSE of a zero-velocity model per term, and no prior-to-target angle near pi.
    n = len(w["t"])
    x0 = rb.sample_prior(jax.random.PRNGKey(1), n, s_r)
    x1 = nub.NonUniformState(*(jnp.asarray(wn[k]) for k in ("pos", "rot", "grip", "tau")))
    t = jax.random.uniform(jax.random.PRNGKey(2), (n,))
    zero = lambda tok, o, tt: jnp.zeros(tok.shape[:2] + (8,))
    mask = None if v.all() else jnp.asarray(v)
    terms, theta = rb.loss(zero, x0, x1, t, jnp.asarray(wn["obs"]), s_r, mask)
    terms, theta = np.asarray(terms).mean(0), np.asarray(theta)[v]
    near_pi = float(np.mean(theta > np.pi - 1e-2))
    # Grip is reported only: unregularized fits have gripper-token blowups, which the regularized fits remove.
    gated = np.array([k != "grip" for k in nub.TERMS])
    oks.append(report("prior_balance", bool(np.all((terms[gated] >= 0.5) & (terms[gated] <= 3.0))) and near_pi == 0.0,
                      "zero-model MSE " + " ".join(f"{k} {x:.3f}" for k, x in zip(nub.TERMS, terms))
                      + f" (grip not gated), max theta {np.degrees(theta.max()):.1f} deg, frac near pi {near_pi}"))

    print(f"pos_scale {1e3 * np.asarray(stats.pos_scale)} mm, rot_scale {np.degrees(s_r):.3f} deg, "
          f"obs_scale {float(stats.obs_scale):.4f}")
    pa = np.abs(w["pos"][v])
    print(f"relative |pos| p50 {1e3 * np.median(pa, 0)} mm, p99 {1e3 * np.percentile(pa, 99, 0)} mm, max {1e3 * pa.max(0)} mm; "
          f"theta p50 {np.degrees(np.median(Rotation.from_matrix(w['rot'][v]).magnitude())):.2f} deg")
    if args.plot:
        plot(wn, x0, v, stats, args.plot)
    print(f"{sum(oks)}/{len(oks)} checks passed")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    main()
