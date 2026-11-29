"""Checks of the two-stage policy (plan.md 11): step 1 models, step 2 normalization, decoders, losses and Executor adapter.

Run from the repo root:
    uv run python scripts/check_two_stage.py
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.flow_matching import spline
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.models.two_stage import PoseRFM, TimingGripperNet
from bezier_rfm.policy.executor import Executor

N, K, OBS, START, POSE = 8, 3, 55, 15, 12


def n_params(model):
    """Count the parameters of a model.

    Args:
        model (nnx.Module): Model.

    Returns:
        int: Number of parameter entries.
    """
    return sum(a.size for a in jax.tree.leaves(nnx.state(model, nnx.Param)))


def grad_report(model, loss_fn):
    """Compute gradients in train mode and summarize them.

    Args:
        model (nnx.Module): Model.
        loss_fn (callable): loss_fn(model) -> scalar.

    Returns:
        tuple: All gradients finite (bool), number of all-zero gradient leaves (int), number of leaves (int).
    """
    model.train()
    grads = nnx.grad(loss_fn)(model)
    leaves = jax.tree.leaves(grads)
    finite = all(bool(jnp.isfinite(g).all()) for g in leaves)
    zero = sum(int(not jnp.any(g != 0)) for g in leaves)
    return finite, zero, len(leaves)


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def step1():
    """Check output shapes, parameter counts, finite gradients and dropout modes of both stages.

    Returns:
        bool: All checks passed.
    """
    ks = jax.random.split(jax.random.PRNGKey(0), 4)
    poses = jax.random.normal(ks[0], (N, 2 * K, POSE))
    obs = jax.random.normal(ks[1], (N, 2, OBS))
    start = jax.random.normal(ks[2], (N, START))
    t = jax.random.uniform(ks[3], (N,))
    ok = True

    s1 = PoseRFM(nnx.Rngs(params=0, dropout=1))
    s1.eval()
    v = s1(poses, obs, start, t)
    ok &= check("stage 1 output shape", v.shape == (N, 2 * K, 6), str(v.shape))
    p1 = n_params(s1)
    ok &= check("stage 1 params ~6.4M", 6.2e6 < p1 < 6.6e6, f"{p1:,}")
    finite, zero, total = grad_report(s1, lambda m: (m(poses, obs, start, t) ** 2).mean())
    ok &= check("stage 1 gradients finite, none all-zero", finite and zero == 0, f"({zero} of {total} leaves zero)")
    s1.eval()
    ok &= check("stage 1 eval mode deterministic", bool(jnp.allclose(s1(poses, obs, start, t), v)))
    s1.train()
    ok &= check("stage 1 train mode uses dropout", not bool(jnp.allclose(s1(poses, obs, start, t), v)))

    s2 = TimingGripperNet(nnx.Rngs(params=0, dropout=1))
    s2.eval()
    dur, tot, grip = s2(poses, obs, start)
    ok &= check("stage 2 output shapes", dur.shape == (N, K, 256) and tot.shape == (N, 256) and grip.shape == (N, 12),
                f"{dur.shape} {tot.shape} {grip.shape}")
    p2 = n_params(s2)
    ok &= check("stage 2 params ~2.5M", 2.3e6 < p2 < 2.7e6, f"{p2:,}")
    finite, zero, total = grad_report(s2, lambda m: sum((o ** 2).mean() for o in m(poses, obs, start)))
    ok &= check("stage 2 gradients finite, none all-zero", finite and zero == 0, f"({zero} of {total} leaves zero)")
    print(f"total params {p1 + p2:,}")

    # Each pose token must reach every output (bidirectional attention, no mask).
    s1.eval()
    jac = jax.jacobian(lambda p: s1(p, obs[:1], start[:1], t[:1])[0].sum(-1))(poses[:1])[:, 0]
    reach = np.asarray(jnp.abs(jac).sum(-1) > 0)
    ok &= check("stage 1 every pose token reaches every output", bool(reach.all()))
    return ok


def step2(windows, scratch):
    """Check normalization, stats I/O, two-hot decoders, losses, sampler and the Executor adapter on real windows.

    Args:
        windows (str): Window HDF5 file.
        scratch (str): Directory for the stats.json round trip.

    Returns:
        bool: All checks passed.
    """
    w = wl.load_windows(windows)
    # val_demos returns positions; map them to demo ids (the pilot ids are not 0..n-1).
    demos = np.unique(w["demo"])
    val = demos[wl.val_demos(len(demos))]
    tr_idx, va_idx = wl.split(w, val)
    tr = {k: v[tr_idx] for k, v in w.items()}
    print(f"{len(tr_idx)} training and {len(va_idx)} validation windows, validation demos {val.tolist()}")
    ok = True

    stats = ts.fit_stats(tr)
    path = Path(scratch) / "stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    wl.save_stats(path, stats, val)
    loaded, _ = wl.load_stats(path, cls=ts.Stats)
    ok &= check("stats save/load round trip", all(bool(jnp.array_equal(a, b)) for a, b in zip(stats, loaded)))

    # Grid-0 knot-0 windows start at eef[0], and both observation frames are frame 0.
    rest = np.flatnonzero((w["grid"] == 0) & (w["knot"] == 0))
    r_obs = np.asarray(ts.quat_to_rot(jnp.asarray(w["obs"][rest, 1, ts.QUAT])), float)
    # The obs eef frame and the action frame differ by a fixed rotation; it must be the same in every demo.
    off = np.swapaxes(r_obs, -1, -2) @ w["q_rot"][rest, 0]
    ang = spline._angle(off[:1], off)
    ok &= check("quat (x, y, z, w) is a fixed frame offset from q_0 at rest starts", ang.max() < 1e-3,
                f"offset angle {np.degrees(spline._angle(np.eye(3), off[0])):.2f} deg, spread {ang.max():.2e} rad "
                f"over {len(rest)} windows")

    cond = ts.make_cond(tr, stats)
    inside = float(jnp.mean(jnp.abs(cond.obs[..., :49]) <= 1.0))
    ok &= check("cond shapes and finite", cond.obs.shape[1:] == (2, 55) and cond.start.shape[1:] == (15,)
                and bool(jnp.isfinite(cond.obs).all() & jnp.isfinite(cond.start).all()),
                f"obs {cond.obs.shape} start {cond.start.shape}")
    ok &= check("percentile-scaled obs mostly in [-1, 1]", 0.95 < inside < 0.99, f"{inside:.4f} inside")

    # Two-hot round trips on the float32 training targets.
    tgt = ts.target_timing(tr)
    for name, y, lo, hi in (("log h", tgt.log_h, stats.log_h_min, stats.log_h_max),
                            ("log T", tgt.log_T, stats.log_T_min, stats.log_T_max)):
        p = ts.two_hot(y, lo, hi)
        d = float((hi - lo) / (ts.N_BINS - 1))
        e_mean = float(jnp.abs(ts.mean_decode(p, lo, hi) - y).max())
        e_q = float(jnp.abs(ts.quantile_decode(p, lo, hi, 0.5) - y).max())
        ok &= check(f"{name} two-hot mean decode exact", e_mean < 1e-5, f"max err {e_mean:.2e}")
        ok &= check(f"{name} two-hot quantile decode within bin/2", e_q <= d / 2, f"max err {e_q / d:.3f} bins")

    probs = jax.nn.softmax(3.0 * jax.random.normal(jax.random.PRNGKey(1), (1000, 3, ts.N_BINS)), -1)
    qs = [ts.quantile_decode(probs, stats.log_h_min, stats.log_h_max, q) for q in (0.1, 0.5, 0.9)]
    ok &= check("quantile monotone q=0.1 <= 0.5 <= 0.9", bool(jnp.all(qs[0] <= qs[1]) & jnp.all(qs[1] <= qs[2])))

    # Losses and sampler with untrained models on one batch.
    b = np.random.default_rng(0).choice(len(tr_idx), 256, replace=False)
    cb = jax.tree.map(lambda a: a[b], cond)
    x1 = jax.tree.map(lambda a: a[b], ts.target_poses(tr))
    tb = jax.tree.map(lambda a: a[b], tgt)
    s1, s2 = PoseRFM(nnx.Rngs(params=0, dropout=1)), TimingGripperNet(nnx.Rngs(params=0, dropout=1))
    s1.eval()
    s2.eval()
    k0, kt = jax.random.split(jax.random.PRNGKey(2))
    x0 = ts.sample_prior(k0, cb.q0_pos, cb.q0_rot, stats)
    l1 = ts.loss1(s1, x0, x1, jax.random.uniform(kt, (256,)), cb, stats).mean(0)
    l2 = ts.loss2(s2, x1, cb, tb, stats).mean(0)
    ok &= check("stage 1 loss finite", bool(jnp.isfinite(l1).all()),
                " ".join(f"{n} {float(v):.3f}" for n, v in zip(ts.TERMS1, l1)))
    ok &= check("stage 2 loss finite", bool(jnp.isfinite(l2).all()),
                " ".join(f"{n} {float(v):.3f}" for n, v in zip(ts.TERMS2, l2)))
    xs = ts.sample(s1, x0, cb, stats, 10)
    orth = float(jnp.abs(jnp.swapaxes(xs.rot, -1, -2) @ xs.rot - jnp.eye(3)).max())
    ok &= check("stage 1 samples finite and on SO(3)", bool(jnp.isfinite(xs.pos).all()) and orth < 1e-5,
                f"max |R^T R - I| {orth:.1e}")

    # Executor adapter: ground truth through the adapter must give the commands of the original window.
    i = int(va_idx[len(va_idx) // 2])
    keys = ("q_pos", "q_rot", "H_pos", "H_rot", "z", "logits", "gripper")
    orig = {k: w[k][i] for k in keys}
    gt = ts.PoseState(np.concatenate([w["q_pos"][i:i + 1, 1:], w["H_pos"][i:i + 1, 1:]], 1),
                      np.concatenate([w["q_rot"][i:i + 1, 1:], w["H_rot"][i:i + 1, 1:]], 1))
    adapted = ts.executor_window(gt, w["h"][i:i + 1], w["gripper"][i:i + 1], 0)
    run = lambda win: Executor(w["q_pos"][i, 0], w["q_rot"][i, 0], w["v0"][i], t0=w["t_start"][i],
                               rest_start=True).step(win, last=True)
    (ia, ca), (io, co) = run(adapted), run(orig)
    ok &= check("adapter matches the original window commands", np.array_equal(ia, io) and np.abs(ca - co).max() < 1e-9,
                f"{len(ca)} commands, max diff {np.abs(ca - co).max():.1e}")

    # Untrained pipeline: Stage 1 sample -> Stage 2 decode -> Executor.
    h, g = ts.predict_timing(s2, xs, cb, stats)
    win = ts.executor_window(xs, h, g, 0)
    r = int(b[0])
    idx, cmds = Executor(tr["q_pos"][r, 0], tr["q_rot"][r, 0], tr["v0"][r], t0=tr["t_start"][r],
                         rest_start=True).step(win)
    ok &= check("pipeline Executor output valid", cmds.ndim == 2 and cmds.shape[1] == 7 and np.isfinite(cmds).all()
                and set(np.unique(cmds[:, 6])) <= {-1.0, 1.0}, f"{cmds.shape}, h {np.round(np.asarray(h[0]), 3)}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="data/robomimic/datasets/tool_hang/ph/windows_K3_c2.50_g5_rest_pilot.hdf5")
    ap.add_argument("--scratch", default="checkpoints/check_two_stage", help="directory for the stats.json round trip")
    args = ap.parse_args()
    ok = step1()
    ok &= step2(args.windows, args.scratch)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
