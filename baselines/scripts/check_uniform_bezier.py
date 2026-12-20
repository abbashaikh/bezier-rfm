"""H52 Stage 1 checks: uniform Bézier windows, reflection, normalization and decode (docs/tool_hang/uniform_bezier_rfm_impl.md §2.4).

Run from the repo root:
    uv run python baselines/scripts/check_uniform_bezier.py                                   # all 200 demos (remote PC)
    uv run python baselines/scripts/check_uniform_bezier.py --fits-dir <dir> --demos 0        # a subset (count and split checks skipped)
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from baselines.uniform_bezier import loader as ub
from bezier_rfm.datasets.split import val_demos
from bezier_rfm.fitting import gripper
from baselines.chunk_rfm import flow as chunk

N_WINDOWS, VAL = 95762, [17, 87, 130, 153]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tool_hang_uniform_bezier.json")
    ap.add_argument("--fits-dir", type=Path, help="override the config's fits_dir")
    ap.add_argument("--demos", type=int, nargs="*", help="demo indices (default: all 200)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--n-sample", type=int, default=2000, help="windows for the token-by-token check")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    fits_dir = args.fits_dir or Path(cfg["fits_dir"])
    with h5py.File(cfg["data"], "r") as f:
        n_all = len(f["data"])
    demo_ids = args.demos if args.demos else list(range(n_all))

    obs = ub.load_obs(cfg["data"], demo_ids)
    fits = ub.load_fits(fits_dir, demo_ids)
    w = ub.make_windows(obs, fits, demo_ids)
    stats = ub.fit_stats(obs, w)
    wn = ub.normalize(w, stats)
    oks = []

    # 1. Window count and validation split (full set only).
    if len(demo_ids) == n_all:
        val = val_demos(n_all, cfg["val_ratio"], cfg["split_seed"])
        oks.append(report("count_split", len(w["t"]) == N_WINDOWS and val.tolist() == VAL,
                          f"{len(w['t'])} windows (expected {N_WINDOWS}), val {val.tolist()} (expected {VAL})"))
    else:
        exp = sum(len(o) - 1 for o in obs)
        oks.append(report("count_subset", len(w["t"]) == exp, f"{len(w['t'])} windows, expected L - 1 summed = {exp}"))

    # 2. Normalized ranges.
    lim = 1.0 + 1e-6
    p_max, o_max = np.abs(wn["pos"]).max(), np.abs(wn["obs"]).max()
    oks.append(report("ranges", p_max <= lim and o_max <= lim, f"max |pos| {p_max:.7f}, max |obs| {o_max:.7f}"))

    # 3. Rotations on SO(3).
    r = wn["rot"].astype(np.float64)
    orth = np.abs(np.swapaxes(r, -1, -2) @ r - np.eye(3)).max()
    det = np.abs(np.linalg.det(r) - 1.0).max()
    oks.append(report("so3", orth < 1e-5 and det < 1e-5, f"max |R^T R - I| {orth:.2e}, max |det - 1| {det:.2e}"))

    # 4. Token 0 is the geodesic reflection of token 2 across token 1 (plan formula, independent of the loader's).
    q_r, h_r = Rotation.from_matrix(w["rot"][:, 1]), Rotation.from_matrix(w["rot"][:, 2])
    h2_r = (q_r * Rotation.from_rotvec(-(q_r.inv() * h_r).as_rotvec())).as_matrix()
    e_p = np.abs(w["pos"][:, 0] - (2 * w["pos"][:, 1] - w["pos"][:, 2])).max()
    e_r = np.abs(w["rot"][:, 0] - h2_r).max()
    e_g = np.abs(w["grip"][:, 0] - (2 * w["grip"][:, 1] - w["grip"][:, 2])).max()
    t0 = w["t"] == 0
    e_0 = max(np.abs(w["pos"][t0, 0] - w["pos"][t0, 1]).max(), np.abs(w["rot"][t0, 0] - w["rot"][t0, 1]).max(),
              np.abs(w["grip"][t0, 0] - w["grip"][t0, 1]).max())
    oks.append(report("reflection", max(e_p, e_r, e_g, e_0) < args.tol,
                      f"pos {e_p:.2e}, rot {e_r:.2e}, grip {e_g:.2e}, t = 0 token0 == q[0] {e_0:.2e}"))

    # 5. Tokens 1..8 equal the stored controls of grid t % 3 at knots t // 3 .. t // 3 + 3 (sampled windows).
    rows = np.random.default_rng(0).choice(len(w["t"]), min(args.n_sample, len(w["t"])), replace=False)
    pos_of = {d: k for k, d in enumerate(demo_ids)}
    err = 0.0
    for n in rows:
        fit = fits[pos_of[int(w["demo"][n])]][int(w["t"][n]) % 3]
        j = int(w["t"][n]) // 3
        for i in range(4):
            for tok, (kq, kh) in ((w["pos"], ("q_pos", "H_pos")), (w["rot"], ("q_rot", "H_rot")), (w["grip"], ("grip_g", "grip_G"))):
                err = max(err, np.abs(tok[n, 1 + 2 * i] - fit[kq][j + i]).max(), np.abs(tok[n, 2 + 2 * i] - fit[kh][j + i]).max())
    oks.append(report("tokens", err < args.tol, f"{len(rows)} windows, max error {err:.2e}"))

    # 6. Decoding normalized windows gives the fit files' decoded actions (pose) and gripper spline.
    e_pos = e_rot = e_grip = 0.0
    n_cmp = 0
    for d in demo_ids:
        for g in range(3):
            with h5py.File(fits_dir / f"demo_{d}_g{g}.hdf5", "r") as f:
                actions, first, n_real = f["actions"][()], int(f.attrs["first_action"]), int(f.attrs["n_real"])
                fit_g, fit_big_g, h, fit_t0 = f["grip_g"][()], f["grip_G"][()], f["h"][()], float(f.attrs["t0"])
            # Windows whose decoded rows t + 1 .. t + 9 lie in the decoded rows first .. n_real of this grid.
            sel = np.flatnonzero((w["demo"] == d) & (w["t"] % 3 == g) & (w["t"] + 1 >= first) & (w["t"] + 9 <= n_real))
            if not len(sel):
                continue
            p, rr = ub.decode_steps(jnp.asarray(wn["pos"][sel]), jnp.asarray(wn["rot"][sel]))
            act = chunk.to_actions(chunk.ChunkState(p, rr, np.zeros(p.shape[:2])), stats)
            ref = actions[w["t"][sel][:, None] + np.arange(1, 10) - first]
            e_pos = max(e_pos, np.abs(act[..., :3] - ref[..., :3]).max())
            rel = Rotation.from_rotvec(act[..., 3:6].reshape(-1, 3)).inv() * Rotation.from_rotvec(ref[..., 3:6].reshape(-1, 3))
            e_rot = max(e_rot, rel.magnitude().max())
            t_cmd = 0.05 * (w["t"][sel][:, None] + np.arange(1, 10)) - fit_t0
            g_ref = gripper.decode(fit_g, fit_big_g, h, t_cmd.ravel()).reshape(t_cmd.shape)
            e_grip = max(e_grip, np.abs(ub.decode_grip(wn["grip"][sel]) - g_ref).max())
            n_cmp += len(sel)
    oks.append(report("decode", n_cmp > 0 and max(e_pos, e_rot, e_grip) < args.tol,
                      f"{n_cmp} windows, pos {e_pos:.2e} m, rot {e_rot:.2e} rad, grip {e_grip:.2e}"))

    print(f"{sum(oks)}/{len(oks)} checks passed; pos range {np.asarray(stats.pos_min)} .. {np.asarray(stats.pos_max)}, "
          f"obs_scale {float(stats.obs_scale):.4f}, grip range [{w['grip'].min():.3f}, {w['grip'].max():.3f}]")
    sys.exit(0 if all(oks) else 1)


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    main()
