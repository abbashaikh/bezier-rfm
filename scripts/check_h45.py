"""Printed checks of the H45 segment RFM policy (docs/h45_architecture.md, docs/h45_implementation_plan.md 5).

Run from the repo root (CPU, so exact-equality checks are deterministic):
    JAX_PLATFORMS=cpu uv run python scripts/check_h45.py
    uv run python scripts/check_h45.py --overfit     # 8-window overfit gate on the GPU
    uv run python scripts/check_h45.py --overfit --handle-rfm
    JAX_PLATFORMS=cpu uv run python scripts/check_h45.py --arch unet   # H48 SegmentUNet model checks
    uv run python scripts/check_h45.py --overfit --arch unet
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.fitting import gripper
from bezier_rfm.flow_matching import h45
from bezier_rfm.flow_matching import two_stage as ts
from bezier_rfm.manifolds import pose
from bezier_rfm.flow_matching import joint as jt
from bezier_rfm.models.joint import SegmentRFM
from bezier_rfm.models.unet import SegmentUNet
from bezier_rfm.policy.executor import window_controls
from bezier_rfm.policy.joint_executor import JointExecutor
from bezier_rfm.training import train
from check_joint import check_executor
from train_h28 import THRESH, select_windows, spline_points

K = h45.K
JITTER = {"pos": 0.010, "rot": 0.026, "vel": 0.15}  # spec 4.2 defaults
SEG_DIM = {False: 19, True: 22}  # segment-token width per handle_rfm mode
_points = jax.jit(spline_points)


def rot_gap(a, b):
    """Return the largest chordal gap |A - B|_F / sqrt(2) between paired rotations (the angle in rad for small gaps).

    Args:
        a (np.ndarray): Rotations, shape (..., 3, 3).
        b (np.ndarray): Rotations, shape (..., 3, 3).

    Returns:
        float: Max gap.
    """
    # arccos of the trace loses precision near angle 0; the chordal norm does not.
    return float(np.max(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=(-2, -1)) / np.sqrt(2.0)))


def check_frames(w):
    """Check R_OFF and the observed anchor on the demo-start windows, where q_0 is the observed grip-site pose.

    Args:
        w (dict): Windows of h45.load_windows.

    Returns:
        None: Nothing.
    """
    i = np.flatnonzero(w["knot"] == 0)
    with jax.enable_x64(True):
        r_eef = np.asarray(ts.quat_to_rot(jnp.asarray(w["obs"][i, -1, ts.QUAT])))
        a_pos, a_rot = (np.asarray(a) for a in h45.anchor(jnp.asarray(w["obs"][i])))
    off = np.abs(np.swapaxes(r_eef, -1, -2) @ w["q_rot"][i, 0] - h45.R_OFF).max()
    dp, dr = np.abs(a_pos - w["q_pos"][i, 0]).max(), rot_gap(a_rot, w["q_rot"][i, 0])
    print(f"[frames] {len(i)} demo starts: |R_eef^T q0_rot - R_OFF| {off:.1e}; anchor vs q_0: pos {dp:.1e} m, rot {dr:.1e} rad")
    assert off < 1e-12 and dp < 1e-12 and dr < 1e-12


def check_v0(w):
    """Check that v0 is grip-site body frame and world_v0 maps it to the world frame, from H_0 = exp_q0((h_1 / 3) v0).

    Args:
        w (dict): Windows of h45.load_windows.

    Returns:
        None: Nothing.
    """
    with jax.enable_x64(True):
        q, hh, s = w["q_rot"][:, 0], w["H_rot"][:, 0], (w["h"][:, :1] / 3.0)
        body = np.asarray(pose.rot_log(jnp.asarray(np.swapaxes(q, -1, -2) @ hh)))
        world = np.asarray(pose.rot_log(jnp.asarray(hh @ np.swapaxes(q, -1, -2))))
        v0w = np.asarray(h45.world_v0(jnp.asarray(q), jnp.asarray(w["v0"])))
    lin = np.abs(w["H_pos"][:, 0] - w["q_pos"][:, 0] - s * w["v0"][:, :3]).max()
    e_body, e_world = np.abs(body - s * w["v0"][:, 3:]).max(), np.abs(world - s * v0w[:, 3:]).max()
    # A wrong frame would show up as the gap between body and world vectors.
    e_swap = np.abs(world - s * w["v0"][:, 3:]).max()
    print(f"[v0] {len(q)} windows: linear {lin:.1e}; body Log(q0^T H0) vs (h1/3) v0 {e_body:.1e}; "
          f"world Log(H0 q0^T) vs (h1/3) world_v0 {e_world:.1e} (frames swapped: {e_swap:.1e})")
    assert lin < 1e-12 and e_body < 1e-10 and e_world < 1e-10


def check_decode(w):
    """Check the round trip H_k -> d_k = log_{q_k}(H_k) -> exp_{q_k}(d_k) in float64 and through target_state in float32.

    Args:
        w (dict): Windows of h45.load_windows.

    Returns:
        None: Nothing.
    """
    hp, hr = w["H_pos"][:, 1:], w["H_rot"][:, 1:]
    with jax.enable_x64(True):
        qp, qr = jnp.asarray(w["q_pos"][:, 1:]), jnp.asarray(w["q_rot"][:, 1:])
        v, om = pose.log(qp, qr, jnp.asarray(hp), jnp.asarray(hr))
        p64, r64 = (np.asarray(a) for a in pose.exp(qp, qr, v, om))
    x = jax.device_get(h45.to_joint(h45.target_state(w)))
    e64 = (np.abs(p64 - hp).max(), rot_gap(r64, hr))
    e32 = (np.abs(x.pos[:, K:] - hp).max(), rot_gap(x.rot[:, K:], hr))
    knots = (np.abs(x.pos[:, :K] - w["q_pos"][:, 1:]).max(), rot_gap(x.rot[:, :K], w["q_rot"][:, 1:]))
    big_g = np.abs(x.big_g - w["grip_G"][:, 1:]).max()
    print(f"[decode] H = exp_q(log_q H): float64 pos {e64[0]:.1e} m rot {e64[1]:.1e} rad; "
          f"float32 target_state pos {e32[0]:.1e} m rot {e32[1]:.1e} rad (knots alone: {knots[0]:.1e} m, {knots[1]:.1e} rad); "
          f"G {big_g:.1e}")
    assert max(e64) < 1e-14 and max(e32) < 1e-6 and big_g < 1e-6

    # handle_rfm: H_k are generated as world poses after the knots, so the decode is the identity.
    poses = np.concatenate([w["q_pos"][:, 1:], hp], 1), np.concatenate([w["q_rot"][:, 1:], hr], 1)
    with jax.enable_x64(True):
        xh64 = jax.device_get(h45.to_joint(h45.target_state(w, jnp.float64, handle_rfm=True)))
    xh = jax.device_get(h45.to_joint(h45.target_state(w, handle_rfm=True)))
    eh64 = (np.abs(xh64.pos - poses[0]).max(), rot_gap(xh64.rot, poses[1]))
    eh32 = (np.abs(xh.pos - poses[0]).max(), rot_gap(xh.rot, poses[1]))
    print(f"[decode handle_rfm] q and H as stored: float64 pos {eh64[0]:.1e} m rot {eh64[1]:.1e} rad; "
          f"float32 pos {eh32[0]:.1e} m rot {eh32[1]:.1e} rad")
    assert max(eh64) < 1e-14 and max(eh32) < 1e-6


def check_cond(w, stats):
    """Check conditioning shapes and ranges, the start-token fields and the jitter.

    Args:
        w (dict): Training windows of h45.load_windows.
        stats (h45.Stats): Scales fitted on w.

    Returns:
        None: Nothing.
    """
    c = jax.device_get(h45.make_cond(w, stats))
    lo, hi = c.obs[..., :49].min(), c.obs[..., :49].max()
    sp = c.start[:, :3]
    print(f"[cond] obs {c.obs.shape}, start {c.start.shape}; obs min-max channels in [{lo:.4f}, {hi:.4f}], "
          f"start pos in [{sp.min():.3f}, {sp.max():.3f}]")
    assert c.obs.shape[1:] == (2, 55) and c.start.shape[1:] == (19,)
    assert abs(lo + 1) < 1e-5 and abs(hi - 1) < 1e-5 and sp.min() >= -1 - 1e-5 and sp.max() <= 1 + 1e-5
    # Start-token layout: pos 3, rot6d 6, lin 3, ang 3, |lin|, |ang|, g0, gv0.
    nrm = np.abs(c.start[:, 15:17] - np.stack([np.linalg.norm(c.start[:, 9:12], axis=-1),
                                                np.linalg.norm(c.start[:, 12:15], axis=-1)], -1)).max()
    rms = np.sqrt(np.mean(c.start[:, 9:15] ** 2, 0))
    print(f"[cond] |v| fields vs norm of v fields {nrm:.1e}; per-axis RMS of normalized v0 {np.round(rms, 3)}")
    assert nrm < 1e-5

    cond = h45.make_cond(w, stats)
    j = jax.device_get(h45.jitter_cond(jax.random.PRNGKey(0), cond, stats, 0.010, 0.026, 0.15))
    same = all(np.array_equal(a, b) for a, b in zip(j[2:], c[2:])) and np.array_equal(j.obs, c.obs)
    d = j.start - c.start
    pos_std = np.std(d[:, :3] * (np.asarray(stats.start_max) - np.asarray(stats.start_min)) / 2, 0)
    v_std = np.std(d[:, 9:15], 0)
    nrm_j = np.abs(j.start[:, 15:17] - np.stack([np.linalg.norm(j.start[:, 9:12], axis=-1),
                                                  np.linalg.norm(j.start[:, 12:15], axis=-1)], -1)).max()
    print(f"[jitter] other fields unchanged {same}; g0/gv0 unchanged {np.array_equal(j.start[:, 17:], c.start[:, 17:])}; "
          f"q0 pos std {np.round(1e3 * pos_std, 2)} mm (want 10); v0 std {np.round(v_std, 3)} (want 0.15); "
          f"|v| of jittered vectors {nrm_j:.1e}")
    assert same and np.array_equal(j.start[:, 17:], c.start[:, 17:]) and nrm_j < 1e-5


def check_prior_path(w, stats, handle_rfm):
    """Check prior shapes, scales and anchor, and that the path ends at the prior and the target.

    Args:
        w (dict): Training windows of h45.load_windows.
        stats (h45.Stats): Scales fitted on w, with the handle scales if handle_rfm.
        handle_rfm (bool): Handles as world poses.

    Returns:
        None: Nothing.
    """
    cond, x1 = h45.make_cond(w, stats), h45.target_state(w, handle_rfm=handle_rfm)
    x0 = h45.sample_prior(jax.random.PRNGKey(1), cond, stats)
    n = x1.y.shape[0]
    assert jax.tree.map(jnp.shape, x0) == jax.tree.map(jnp.shape, x1)
    step0 = float(jnp.sqrt(jnp.mean((x0.pos[:, 0] - cond.a_pos) ** 2)))
    rms = lambda a: np.round(np.sqrt(np.mean(np.asarray(a) ** 2, axis=tuple(range(a.ndim - 1)))), 4)
    # Handle offsets of the prior: the drawn tangents, or log_{q_k}(H_k) of the coupled world-frame handles.
    d = jnp.concatenate(pose.log(x0.pos[:, :K], x0.rot[:, :K], x0.pos[:, K:], x0.rot[:, K:]), -1) if handle_rfm else x0.d
    print(f"[prior handle_rfm={handle_rfm}] shapes {[a.shape for a in x0]}; step-0 RMS {step0:.4f} "
          f"(knot_pos[0] {float(stats.knot_pos[0]):.4f}); handle offset RMS {rms(d)} (handle_pos "
          f"{float(stats.handle_pos):.4f}, handle_rot {float(stats.handle_rot):.4f}); "
          f"mean g - g0 {float(jnp.mean(x0.g - cond.g0[:, None])):.4f}, mean dG {float(jnp.mean(x0.dG)):.4f}")
    gap = 0.0
    for t, ref in ((0.0, x0), (1.0, x1)):
        xt, _ = h45.path(x0, x1, jnp.full(n, t))
        gap = max(gap, max(float(jnp.abs(a - b).max(initial=0.0)) for a, b in zip(xt, ref)))
    print(f"[path handle_rfm={handle_rfm}] max |x_t - endpoint| at t = 0 and 1: {gap:.1e}")
    assert gap < 1e-5


def check_executor_h45(w, handle_rfm):
    """Chain the grid-0 windows of each demo through JointExecutor twice, from raw windows and from H45 targets.

    The H45 path is target_state -> to_joint -> jt.executor_window in float64, the same decode as inference.

    Args:
        w (dict): Windows of h45.load_windows.
        handle_rfm (bool): Handles as world poses.

    Returns:
        None: Nothing.
    """
    with jax.enable_x64(True):
        xj = jax.device_get(h45.to_joint(h45.target_state(w, jnp.float64, handle_rfm=handle_rfm)))
    # GT log h stays unclipped: the oracle needs exact durations.
    h = np.exp(xj.y)
    cmd_gap, hand, n_cmd, n_win, contiguous = 0.0, np.zeros(5), 0, 0, True
    for demo in np.unique(w["demo"]):
        sel = np.flatnonzero((w["demo"] == demo) & (w["grid"] == 0))
        sel = sel[np.argsort(w["knot"][sel])]
        sel = sel[:np.argmax(np.diff(np.r_[w["knot"][sel], 10**9]) != 1) + 1]
        i0 = sel[0]
        args = (w["q_pos"][i0, 0], w["q_rot"][i0, 0], w["v0"][i0])
        kw = {"rest_start": True, "g0": w["grip_g"][i0, 0], "gv0": w["grip_v0"][i0]}
        ref, ex = JointExecutor(*args, **kw), JointExecutor(*args, **kw)
        idx_all = []
        for a, i in enumerate(sel):
            raw = {"q_pos": w["q_pos"][i], "q_rot": w["q_rot"][i], "H_pos": w["H_pos"][i], "H_rot": w["H_rot"][i],
                   "z": np.log(w["h"][i].sum()), "logits": np.log(w["h"][i]), "grip_g": w["grip_g"][i, 1:],
                   "grip_G": w["grip_G"][i, 1:]}
            last = a == len(sel) - 1
            idx_r, cmd_r = ref.step(raw, last)
            idx, cmd = ex.step(jt.executor_window(xj, h, i), last)
            assert np.array_equal(idx, idx_r)
            cmd_gap = max(cmd_gap, float(np.abs(cmd - cmd_r).max(initial=0.0)))
            idx_all.append(idx)
            if not last:
                # C1 handover: the state handed on equals the start state stored in the next window.
                j = sel[a + 1]
                hand = np.maximum(hand, [np.abs(ex.q_pos - w["q_pos"][j, 0]).max(),
                                         np.abs(ex.q_rot - w["q_rot"][j, 0]).max(), np.abs(ex.v - w["v0"][j]).max(),
                                         abs(ex.g - w["grip_g"][j, 0]), abs(ex.gv - w["grip_v0"][j])])
        idx_all = np.concatenate(idx_all)
        contiguous &= bool(np.array_equal(idx_all, np.arange(idx_all[0], idx_all[0] + len(idx_all))))
        n_cmd, n_win = n_cmd + len(idx_all), n_win + len(sel)
    print(f"[executor h45 handle_rfm={handle_rfm}] {n_win} chained windows, {n_cmd} commands, 20 Hz indices contiguous {contiguous}; "
          f"max |cmd(h45) - cmd(raw)| {cmd_gap:.1e}; handover gaps q_pos {hand[0]:.1e} q_rot {hand[1]:.1e} "
          f"v0 {hand[2]:.1e} g {hand[3]:.1e} gv {hand[4]:.1e}")
    assert contiguous and cmd_gap < 1e-14 and hand.max() < 1e-12


def perturb_segment(key, x, j):
    """Change every generated variable of segment j: knot pose, handle (tangent or world pose), log h, gripper channel.

    Args:
        key (jax.Array): PRNG key.
        x (h45.State): States.
        j (int): Segment index (0-based).

    Returns:
        h45.State: States with segment j changed.
    """
    e = jax.random.normal(key, (x.pos.shape[0], 6 + 6 + 3))
    # Knot q_j, and with handle_rfm also the world handle H_j at row K + j.
    rows = (j, K + j) if x.pos.shape[1] == 2 * K else (j,)
    pos, rot = x.pos, x.rot
    for i, c in zip(rows, (0, 6)):
        p, r = pose.exp(pos[:, i], rot[:, i], 0.05 * e[:, c:c + 3], 0.3 * e[:, c + 3:c + 6])
        pos, rot = pos.at[:, i].set(p), rot.at[:, i].set(r)
    return h45.State(pos, rot, x.d.at[:, j].add(0.02 * e[:, 6:6 + x.d.shape[-1]]),
                     x.y.at[:, j].add(0.5 * e[:, 12]), x.g.at[:, j].add(0.5 * e[:, 13]), x.dG.at[:, j].add(0.3 * e[:, 14]))


def check_model(w, stats, causal, handle_rfm):
    """Check parameter count, output shape, finite loss and gradients, and causal invariance across segments.

    Args:
        w (dict): Training windows of h45.load_windows.
        stats (h45.Stats): Scales fitted on w, with the handle scales if handle_rfm.
        causal (bool): Build the model with the causal mask.
        handle_rfm (bool): Handles as world poses.

    Returns:
        bool: True when segment k is unchanged by every perturbation of the later segments.
    """
    model = SegmentRFM(nnx.Rngs(params=0, dropout=1), seg_dim=SEG_DIM[handle_rfm], causal=causal)
    n_params = sum(a.size for a in jax.tree.leaves(nnx.state(model, nnx.Param)))
    rows = np.random.default_rng(0).choice(len(w["demo"]), 64, replace=False)
    sub = {k: v[rows] for k, v in w.items()}
    x1, cond = h45.target_state(sub, handle_rfm=handle_rfm), h45.make_cond(sub, stats)
    key = jax.random.PRNGKey(0)
    x0, t = h45.sample_prior(key, cond, stats), jax.random.uniform(key, (64,))
    model.train()
    terms = h45.loss(model, x0, x1, t, cond, stats)
    grads = nnx.grad(lambda m: (h45.loss(m, x0, x1, t, cond, stats) * h45.LOSS_WEIGHTS).sum(1).mean())(model)
    finite = all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads)) and bool(jnp.all(jnp.isfinite(terms)))
    # FiLM starts at zero; its kernel must still get a gradient so it can learn.
    film_grad = float(jnp.abs(grads.layers[0].film.kernel[...]).max())
    print(f"[model causal={causal} handle_rfm={handle_rfm}] {n_params / 1e6:.3f}M parameters; loss terms "
          f"{dict(zip(h45.TERMS, np.asarray(terms.mean(0)).round(3).tolist()))}; finite grads {finite}; "
          f"max |grad| of layer-0 FiLM kernel {film_grad:.1e}")
    assert finite and film_grad > 0

    # Non-zero FiLM weights, so the test also covers the FiLM path.
    model.eval()
    for i, layer in enumerate(model.layers):
        layer.film.kernel[...] = 0.05 * jax.random.normal(jax.random.PRNGKey(10 + i), layer.film.kernel.shape)
    xt, _ = h45.path(x0, x1, t)
    out = lambda x: model(*h45.features(x, stats), cond.obs, cond.start, t)
    base = out(xt)
    assert base.shape == (64, K, 15)
    ok = True
    for j in (1, 2):
        diff = np.asarray(jnp.abs(out(perturb_segment(jax.random.PRNGKey(j), xt, j)) - base).max(axis=(0, 2)))
        ok &= bool(np.all(diff[:j] < 1e-6))
        print(f"[causal={causal} handle_rfm={handle_rfm}] perturb segment {j + 1}: max output change per segment {np.array2string(diff, precision=2)}")
    return ok


def check_unet(w, stats, handle_rfm):
    """Check the SegmentUNet parameter count, output shape, finite gradients, and jitted loss and sampler.

    Args:
        w (dict): Training windows of h45.load_windows.
        stats (h45.Stats): Scales fitted on w, with the handle scales if handle_rfm.
        handle_rfm (bool): Handles as world poses.
    """
    model = SegmentUNet(nnx.Rngs(params=0), seg_dim=SEG_DIM[handle_rfm])
    n_params = sum(a.size for a in jax.tree.leaves(nnx.state(model, nnx.Param)))
    rows = np.random.default_rng(0).choice(len(w["demo"]), 64, replace=False)
    sub = {k: v[rows] for k, v in w.items()}
    x1, cond = h45.target_state(sub, handle_rfm=handle_rfm), h45.make_cond(sub, stats)
    key = jax.random.PRNGKey(0)
    x0, t = h45.sample_prior(key, cond, stats), jax.random.uniform(key, (64,))
    out = model(*h45.features(h45.path(x0, x1, t)[0], stats), cond.obs, cond.start, t)
    loss = lambda m: (h45.loss(m, x0, x1, t, cond, stats) * h45.LOSS_WEIGHTS).sum(1).mean()
    grads = jax.tree.leaves(nnx.grad(loss)(model))
    finite = all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    n_zero = sum(bool(jnp.all(g == 0)) for g in grads)
    xs = nnx.jit(lambda m: h45.sample(m, x0, cond, stats, 3))(model)
    print(f"[unet handle_rfm={handle_rfm}] {n_params / 1e6:.3f}M parameters; output {out.shape}; jit loss "
          f"{float(nnx.jit(loss)(model)):.3f}; finite grads {finite}; all-zero grad leaves {n_zero}/{len(grads)}; "
          f"finite samples {bool(jnp.all(jnp.isfinite(xs.pos)))}")
    assert 65e6 < n_params < 68e6 and out.shape == (64, K, 15) and finite and n_zero == 0
    assert bool(jnp.all(jnp.isfinite(xs.pos)))


def sample_scores(xj, h, i, ws, ex_args):
    """Score one sample against its target window in float64: pose RMS, timing error, gripper match, knot jumps.

    Args:
        xj (jt.State): Decoded samples, float64.
        h (np.ndarray): Sampled durations, shape (n, K).
        i (int): Sample row.
        ws (dict): Selected window arrays.
        ex_args (tuple): Window row, then start pose, velocity, g0 and gv0 of that window.

    Returns:
        tuple: Scores (dict) and the right-side velocity at knot 1 (6,).
    """
    win, q0p, q0r, v0, g0, gv0 = ex_args
    c, hs = window_controls(jt.executor_window(xj, h, i), q0p, q0r, v0)
    raw = {k: ws[k][win] for k in ("q_pos", "q_rot", "H_pos", "H_rot")} | {"z": np.log(ws["h"][win].sum()),
                                                                           "logits": np.log(ws["h"][win])}
    ct, ht = window_controls(raw, q0p, q0r, v0)
    p, r, left, right = (np.asarray(a) for a in _points(c, jnp.asarray(hs)))
    tp, tr, _, _ = (np.asarray(a) for a in _points(ct, jnp.asarray(ht)))
    ang = np.linalg.norm(np.asarray(pose.rot_log(jnp.asarray(np.swapaxes(r, -1, -2) @ tr))), axis=-1)
    t = np.arange(0.0, ht.sum(), 0.05)
    ref = gripper.decode(np.r_[g0, ws["grip_g"][win, 1:]], np.r_[g0 + ht[0] / 3 * gv0, ws["grip_G"][win, 1:]], ht, t) > 0
    # The sampled channel ends at sum(h); after that it holds its last value.
    out = gripper.decode(np.r_[g0, xj.g[i]], np.r_[g0 + hs[0] / 3 * gv0, xj.big_g[i]], hs, np.minimum(t, hs.sum())) > 0
    s = {"pos_mm": 1e3 * np.sqrt(np.mean(np.sum((p - tp) ** 2, -1))), "rot_deg": np.degrees(np.sqrt(np.mean(ang ** 2))),
         "time_ms": 1e3 * max(np.abs(hs - ht).max(), abs(hs.sum() - ht.sum())), "grip": bool(np.all(out == ref)),
         "jump": float(np.abs(left[:-1] - right[1:]).max())}
    s["pass"] = (s["pos_mm"] <= THRESH["pos_mm"]) & (s["rot_deg"] <= THRESH["rot_deg"]) & \
        (s["time_ms"] <= THRESH["time_ms"]) & s["grip"]
    return s, right[1]


def overfit(args, w, tr, stats):
    """Overfit eight windows (H28 selection) with dropout 0 and jitter on, then check recovery, C1 and q_0 invariance.

    Args:
        args (argparse.Namespace): steps, block_steps, draws, n_samples, nfe, seed, handle_rfm, arch.
        w (dict): All windows of h45.load_windows.
        tr (np.ndarray): Training window indices.
        stats (h45.Stats): Scales fitted on the training windows.

    Returns:
        None: Nothing.
    """
    sel = select_windows(w, np.isin(np.arange(len(w["demo"])), tr))
    ws = {k: v[sel] for k, v in w.items()}
    n_win, ns = len(sel), args.n_samples
    for i in range(n_win):
        print(f"  window {i}: demo {ws['demo'][i]} knot {ws['knot'][i]} T {ws['h'][i].sum():.3f} s")
    x1_win, cond_win = h45.target_state(ws, handle_rfm=args.handle_rfm), h45.make_cond(ws, stats)
    rep = jnp.repeat(jnp.arange(n_win), args.draws)
    x1_b, cond_b = wl.take(x1_win, rep), wl.take(cond_win, rep)

    def loss_fn(m, key):
        k0, kt, kj = jax.random.split(key, 3)
        c = h45.jitter_cond(kj, cond_b, stats, JITTER["pos"], JITTER["rot"], JITTER["vel"])
        terms = h45.loss(m, h45.sample_prior(k0, c, stats), x1_b, jax.random.uniform(kt, rep.shape), c, stats).mean(0)
        return jnp.sum(terms * h45.LOSS_WEIGHTS), terms

    if args.arch == "unet":
        model = SegmentUNet(nnx.Rngs(params=args.seed), seg_dim=SEG_DIM[args.handle_rfm])
    else:
        model = SegmentRFM(nnx.Rngs(params=args.seed, dropout=args.seed + 1), seg_dim=SEG_DIM[args.handle_rfm],
                           dropout=0.0)
    t0 = time.time()
    log_fn = lambda b, losses, aux, lr, ema: print(
        f"block {b} step {(b + 1) * args.block_steps} loss {losses.mean():.4f} "
        + " ".join(f"{n} {a:.4f}" for n, a in zip(h45.TERMS, aux.mean(0))) + f" {time.time() - t0:.0f}s", flush=True)
    ema, _, _ = train(model, loss_fn, jax.random.PRNGKey(args.seed + 2), args.steps // args.block_steps,
                      args.block_steps, 1e-4, 100, log_fn=log_fn)
    nnx.update(model, ema)
    model.eval()

    # ---- samples (float32, default device): recorded inputs, handover, and q_0 shifted by 20 mm
    sample_fn = jax.jit(lambda m, x0, c: h45.sample(m, x0, c, stats, args.nfe))
    isamp = np.repeat(np.arange(n_win), ns)
    cs = wl.take(cond_win, jnp.asarray(isamp))
    x0s = h45.sample_prior(jax.random.PRNGKey(100), cs, stats)
    xs = sample_fn(model, x0s, cs)
    xj, h = jax.device_get((h45.to_joint(xs), h45.durations(xs, stats)))
    shift = jax.random.normal(jax.random.PRNGKey(102), (len(isamp), 3))
    shift = 0.020 * shift / jnp.linalg.norm(shift, axis=-1, keepdims=True)
    cs_shift = h45.make_cond_from(jnp.asarray(ws["obs"][isamp], jnp.float32), cs.q0_pos + shift, cs.q0_rot, cs.v0,
                                  cs.g0, cs.gv0, stats)
    xs_shift = jax.device_get(sample_fn(model, x0s, cs_shift))
    # Handover: window B = A + 1 knot, started from the JointExecutor state after A's sampled window.
    a_rows = np.flatnonzero(isamp % 2 == 0)
    start = lambda i: (ws["q_pos"][i, 0], ws["q_rot"][i, 0], ws["v0"][i], ws["grip_g"][i, 0], ws["grip_v0"][i])
    exs = []
    for j in a_rows:
        q0p, q0r, v0, g0, gv0 = start(isamp[j])
        ex = JointExecutor(q0p, q0r, v0, rest_start=True, g0=g0, gv0=gv0)
        ex.step(jt.executor_window(xj, h, j))
        exs.append(ex)
    b_win = isamp[a_rows] + 1
    f32 = lambda a: jnp.asarray(np.stack(a), jnp.float32)
    ch = h45.make_cond_from(f32(ws["obs"][b_win]), f32([e.q_pos for e in exs]), f32([e.q_rot for e in exs]),
                            f32([e.v for e in exs]), f32([e.g for e in exs]), f32([e.gv for e in exs]), stats)
    xh = sample_fn(model, h45.sample_prior(jax.random.PRNGKey(101), ch, stats), ch)
    xhj, hh = jax.device_get((h45.to_joint(xh), h45.durations(xh, stats)))

    # ---- scores in float64 on the CPU (the C1 limit 1e-4 is near float32 noise)
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        f64 = lambda tree: jax.tree.map(lambda a: np.asarray(a, np.float64), tree)
        xj, xhj, h, hh = f64(xj), f64(xhj), f64(h), f64(hh)
        scores, right1 = zip(*[sample_scores(xj, h, j, ws, (isamp[j], *start(isamp[j]))) for j in range(len(isamp))])
        h_jump = []
        for a, (j, ex) in enumerate(zip(a_rows, exs)):
            # A's planned velocity at knot 1 against B's start velocity on its first segment.
            c_b, h_b = window_controls(jt.executor_window(xhj, hh, a), ex.q_pos, ex.q_rot, ex.v)
            h_jump.append(float(np.abs(right1[j] - np.asarray(_points(c_b, jnp.asarray(h_b))[3][0])).max()))
    h_jump = np.array(h_jump)

    print(f"\n[overfit] nfe {args.nfe}, {ns} samples per window; pass = pos <= {THRESH['pos_mm']} mm RMS, "
          f"rot <= {THRESH['rot_deg']} deg RMS, timing <= {THRESH['time_ms']} ms, gripper 100 %")
    print("| win | demo | knot | pose | timing | gripper | all | pass | max pos (mm) | max rot (deg) | max time (ms) "
          "| max knot jump | max handover jump |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    win_pass = []
    for i in range(n_win):
        s = [scores[j] for j in np.flatnonzero(isamp == i)]
        cnt = lambda f: sum(bool(f(q)) for q in s)
        n_ok = cnt(lambda q: q["pass"])
        win_pass.append(n_ok >= 8 * ns // 10)
        hj = h_jump[isamp[a_rows] == i - 1] if i % 2 else None
        print(f"| {i} | {ws['demo'][i]} | {ws['knot'][i]} | {cnt(lambda q: q['pos_mm'] <= THRESH['pos_mm'] and q['rot_deg'] <= THRESH['rot_deg'])}/{ns} "
              f"| {cnt(lambda q: q['time_ms'] <= THRESH['time_ms'])}/{ns} | {cnt(lambda q: q['grip'])}/{ns} | {n_ok}/{ns} "
              f"| {'yes' if win_pass[-1] else 'NO'} | {max(q['pos_mm'] for q in s):.2f} | {max(q['rot_deg'] for q in s):.2f} "
              f"| {max(q['time_ms'] for q in s):.1f} | {max(q['jump'] for q in s):.1e} | {'—' if hj is None else f'{hj.max():.1e}'} |")
    jump = max(max(q["jump"] for q in scores), h_jump.max())
    print(f"[overfit] recovery {sum(win_pass)}/{n_win} windows; max C1 jump (knots and handover) {jump:.1e} "
          f"(limit {THRESH['jump']})")

    # q_0 invariance: q_1 should follow the observations, not the 20 mm shift of q_0.
    d_shift = 1e3 * np.linalg.norm(xs_shift.pos[:, 0] - np.asarray(xs.pos[:, 0]), axis=-1)
    e_shift = 1e3 * np.linalg.norm(xs_shift.pos[:, 0] - ws["q_pos"][isamp, 1], axis=-1)
    e_base = 1e3 * np.linalg.norm(np.asarray(xs.pos[:, 0]) - ws["q_pos"][isamp, 1], axis=-1)
    print(f"[q0 shift 20 mm] |q_1(shifted) - q_1| median {np.median(d_shift):.2f} mm, max {d_shift.max():.2f} mm; "
          f"q_1 error to target median {np.median(e_base):.2f} -> {np.median(e_shift):.2f} mm, "
          f"max {e_base.max():.2f} -> {e_shift.max():.2f} mm")
    assert all(win_pass) and jump < THRESH["jump"] and np.median(d_shift) < 4.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="data/robomimic/datasets/tool_hang/ph/windows_K3_c2.50_g5_rest_pilot_joint.hdf5")
    ap.add_argument("--overfit", action="store_true", help="run only the 8-window overfit gate (GPU)")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--block-steps", type=int, default=500)
    ap.add_argument("--draws", type=int, default=4, help="prior draws per window per batch (batch = 8 x draws)")
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--handle-rfm", action="store_true", help="overfit gate with world-frame handles")
    ap.add_argument("--arch", choices=["h45", "unet"], default="h45", help="network of the model checks and overfit gate")
    args = ap.parse_args()

    w = h45.load_windows(args.windows)
    demos = np.unique(w["demo"])
    tr, _ = wl.split(w, demos[wl.val_demos(len(demos))])
    wt = {k: v[tr] for k, v in w.items()}
    print(f"{len(w['demo'])} windows, {len(tr)} training")
    if args.overfit:
        overfit(args, w, tr, h45.fit_stats(wt, handle_rfm=args.handle_rfm))
        return
    stats = h45.fit_stats(wt, handle_rfm=True)
    if args.arch == "unet":
        # The data, frame and executor checks do not depend on the network; run them with --arch h45.
        for handle_rfm in (False, True):
            check_unet(wt, stats if handle_rfm else h45.fit_stats(wt), handle_rfm)
        print("all checks passed")
        return
    print("[stats] " + ", ".join(f"{k} {np.round(np.asarray(v), 4).tolist()}" for k, v in stats._asdict().items()
                                 if np.size(v) <= 3))
    assert all(bool(jnp.all(jnp.isfinite(a))) for a in stats)
    # Without handle_rfm only the handle scales are left unset.
    stats_d = h45.fit_stats(wt)
    assert stats_d.h_pos_scale is None and all(bool(jnp.array_equal(a, b)) for a, b in zip(stats_d[:-2], stats[:-2]))

    check_frames(w)
    check_v0(w)
    check_decode(w)
    check_cond(wt, stats)
    check_executor(args.windows, w)
    for handle_rfm, s in ((False, stats_d), (True, stats)):
        check_prior_path(wt, s, handle_rfm)
        check_executor_h45(w, handle_rfm)
        assert check_model(wt, s, causal=True, handle_rfm=handle_rfm)
        # Ablation: without the mask, earlier segments must see the later ones.
        assert not check_model(wt, s, causal=False, handle_rfm=handle_rfm)
    print("all checks passed")


if __name__ == "__main__":
    main()
