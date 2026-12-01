"""Printed checks of the joint RFM policy (plan.md 12): data, scales, network, sampler and JointExecutor.

Run from the repo root:
    uv run python scripts/check_joint.py --windows data/robomimic/datasets/tool_hang/ph/windows_K3_c2.50_g5_rest_pilot_joint.hdf5
"""

import argparse

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.fitting import gripper
from bezier_rfm.flow_matching import joint as jt
from bezier_rfm.models.joint import JointRFM
from bezier_rfm.policy.joint_executor import JointExecutor

K = jt.K


def check_end_handle(path, w):
    """Compare the window channel on its last segment with the fit channel, before and after the G_K rescale.

    Args:
        path (str): Joint window file.
        w (dict): Windows of jt.load_windows.

    Returns:
        None: Nothing.
    """
    with h5py.File(path, "r") as f:
        raw_end = f["windows"]["grip_G"][:, K]
        gap_raw, gap_fixed = [], []
        for stem, group in f["fits"].items():
            name, grid = stem.rsplit("_g", 1)
            sel = np.flatnonzero((w["demo"] == int(name.split("_")[1])) & (w["grid"] == int(grid)))
            h_fit, ctrl = group["h"][:], group["grip_controls"][:]
            tau = np.r_[0.0, np.cumsum(h_fit)]
            for i in sel:
                j, h = w["knot"][i], w["h"][i]
                t = h[:-1].sum() + np.linspace(0.0, h[-1], 7)
                ref = gripper.decode(ctrl[:len(h_fit) + 1], ctrl[len(h_fit) + 1:], h_fit, tau[j] + t)
                g, big_g = w["grip_g"][i], w["grip_G"][i]
                gap_fixed.append(np.abs(gripper.decode(g, big_g, h, t) - ref).max())
                gap_raw.append(np.abs(gripper.decode(g, np.r_[big_g[:K], raw_end[i]], h, t) - ref).max())
    print(f"[G_K] segment-3 channel vs fit, max |diff|: stored {max(gap_raw):.3e}, rescaled {max(gap_fixed):.3e}")
    assert max(gap_fixed) < 1e-9


def check_executor(path, w):
    """Chain the ground-truth grid-0 windows of each fit through JointExecutor (m = 1) and compare the gripper commands.

    Args:
        path (str): Joint window file.
        w (dict): Windows of jt.load_windows.

    Returns:
        None: Nothing.
    """
    bad, total, pos_gap = 0, 0, 0.0
    with h5py.File(path, "r") as f:
        for stem, group in f["fits"].items():
            name, grid = stem.rsplit("_g", 1)
            if int(grid) != 0:
                continue
            sel = np.flatnonzero((w["demo"] == int(name.split("_")[1])) & (w["grid"] == 0))
            sel = sel[np.argsort(w["knot"][sel])]
            sel = sel[:np.argmax(np.diff(np.r_[w["knot"][sel], 10**9]) != 1) + 1]
            assert w["knot"][sel[0]] == 0 and w["grip_v0"][sel[0]] == 0.0
            ex = JointExecutor(w["q_pos"][sel[0], 0], w["q_rot"][sel[0], 0], w["v0"][sel[0]], rest_start=True,
                               g0=w["grip_g"][sel[0], 0], gv0=0.0)
            targets, n_real = group["targets"][:], int(group.attrs["targets_n_real"])
            for i in sel:
                win = {"q_pos": w["q_pos"][i], "q_rot": w["q_rot"][i], "H_pos": w["H_pos"][i], "H_rot": w["H_rot"][i],
                       "z": np.log(w["h"][i].sum()), "logits": np.log(w["h"][i]), "grip_g": w["grip_g"][i, 1:],
                       "grip_G": w["grip_G"][i, 1:]}
                idx, cmds = ex.step(win)
                # Command i is targets row i + 1 (row 0 is the start pose).
                real = idx + 1 <= n_real
                bad += int(np.sum(cmds[real, 6] != targets[idx[real] + 1, 6]))
                total += int(real.sum())
                pos_gap = max(pos_gap, float(np.abs(cmds[real, :3] - targets[idx[real] + 1, :3]).max(initial=0.0)))
    print(f"[executor] chained GT windows: {bad} gripper mismatches in {total} real commands; "
          f"max position gap to the raw commands {1e3 * pos_gap:.2f} mm (fit error)")
    assert bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="data/robomimic/datasets/tool_hang/ph/windows_K3_c2.50_g5_rest_pilot_joint.hdf5")
    args = ap.parse_args()

    w = jt.load_windows(args.windows)
    print(f"{len(w['demo'])} windows")
    check_end_handle(args.windows, w)
    check_executor(args.windows, w)

    demos = np.unique(w["demo"])
    tr, _ = wl.split(w, demos[wl.val_demos(len(demos))])
    stats = jt.fit_stats({k: v[tr] for k, v in w.items()})
    print("[stats] " + ", ".join(f"{k} {float(getattr(stats, k)):.4f}" for k in
                                 ("mu_h", "sigma_h", "s_g", "s_big_g", "s_gp", "gv0_rms", "pos_scale", "rot_scale")))
    assert all(bool(jnp.all(jnp.isfinite(a))) for a in stats)

    model = JointRFM(nnx.Rngs(params=0, dropout=1))
    model.train()
    n_params = sum(a.size for a in jax.tree.leaves(nnx.state(model, nnx.Param)))
    print(f"[model] {n_params / 1e6:.2f}M parameters")

    rows = np.random.default_rng(0).choice(tr, 64)
    sub = {k: v[rows] for k, v in w.items()}
    x1, cond = jt.target_state(sub), jt.make_cond(sub, stats)
    key = jax.random.PRNGKey(0)
    x0 = jt.sample_prior(key, cond, stats)
    t = jax.random.uniform(key, (64,))
    terms = jt.loss(model, x0, x1, t, cond, stats)
    print(f"[loss] terms {dict(zip(jt.TERMS, np.asarray(terms.mean(0)).round(3)))}")
    grads = nnx.grad(lambda m: jt.loss(m, x0, x1, t, cond, stats).sum(1).mean())(model)
    finite = all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))
    print(f"[grad] finite {finite}")
    assert finite and bool(jnp.all(jnp.isfinite(terms)))

    # A perfect velocity gives zero loss: x0 + (x1 - x0) and the pose geodesic end at x1.
    xt, u = jt.path(x0, x1, jnp.ones(64))
    print(f"[path] |x_1 - target| pos {float(jnp.abs(xt.pos - x1.pos).max()):.1e}, y {float(jnp.abs(xt.y - x1.y).max()):.1e}, "
          f"G {float(jnp.abs(xt.big_g - x1.big_g).max()):.1e}")

    model.eval()
    xs = jt.sample(model, x0, cond, stats, 10)
    h = jt.durations(xs, stats)
    ok = all(bool(jnp.all(jnp.isfinite(a))) for a in xs)
    win = jt.executor_window(xs, h, 0)
    print(f"[sample] finite {ok}; window keys {sorted(win)}; h {np.round(win['logits'], 3)}")
    assert ok
    print("all checks passed")


if __name__ == "__main__":
    main()
