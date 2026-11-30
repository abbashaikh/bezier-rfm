"""H38: check whether Stage 2 durations agree with the poses Stage 1 samples (plan.md 11, H38).

Combinations: A = GT poses + GT h, B = GT poses + Stage 2 h, C = S1 poses + GT h, D = S1 poses + Stage 2 h,
O = S1 poses + oracle h (best fit of the GT window curve).

Run from the repo root:
    uv run python scripts/check_consistency.py --pose-run checkpoints/h36_pose_full \
        --timing-run checkpoints/h36_timing_full
"""

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax
from flax import nnx

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from check_jitter import latest, pose_gap  # noqa: E402
from bezier_rfm.datasets import window_loader as wl  # noqa: E402
from bezier_rfm.datasets.windows import CONTROL_DT  # noqa: E402
from bezier_rfm.fitting import bezier, so3  # noqa: E402
from bezier_rfm.flow_matching import two_stage as ts  # noqa: E402
from bezier_rfm.models.two_stage import PoseRFM, TimingGripperNet  # noqa: E402
from bezier_rfm.training import load_params  # noqa: E402

K = ts.K
TOL = 1e-9
COMBOS = "ABCDO"
# Categorical slots 1-5 of the dataviz reference palette, one fixed color per combination.
COLORS = dict(zip(COMBOS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))


def controls(q0_pos, q0_rot, v0, x_pos, x_rot, h):
    """Build the controls of one window as Executor.step does, with H_0 = exp_{q0}((h_1 / 3) v0).

    Args:
        q0_pos (jnp.ndarray): Start position, shape (3,).
        q0_rot (jnp.ndarray): Start rotation, shape (3, 3).
        v0 (jnp.ndarray): Start velocity, linear and body angular, shape (6,).
        x_pos (jnp.ndarray): Knot then handle positions q_1..q_K, H_1..H_K, shape (2K, 3).
        x_rot (jnp.ndarray): Knot then handle rotations, shape (2K, 3, 3).
        h (jnp.ndarray): Segment durations in s, shape (K,).

    Returns:
        bezier.Controls: Controls with K + 1 knots.
    """
    # Same as executor.window_controls, in jax so it can be vmapped and differentiated.
    step = h[0] / 3 * v0
    return bezier.Controls(jnp.concatenate([q0_pos[None], x_pos[:K]]), jnp.concatenate([q0_rot[None], x_rot[:K]]),
                           jnp.concatenate([(q0_pos + step[:3])[None], x_pos[K:]]),
                           jnp.concatenate([(q0_rot @ so3.exp(step[3:]))[None], x_rot[K:]]))


def curve_points(q0_pos, q0_rot, v0, x_pos, x_rot, h, t):
    """Decode one window at times t, holding the end pose after the last knot.

    Args:
        q0_pos (jnp.ndarray): Start position, shape (3,).
        q0_rot (jnp.ndarray): Start rotation, shape (3, 3).
        v0 (jnp.ndarray): Start velocity, shape (6,).
        x_pos (jnp.ndarray): Knot then handle positions, shape (2K, 3).
        x_rot (jnp.ndarray): Knot then handle rotations, shape (2K, 3, 3).
        h (jnp.ndarray): Segment durations in s, shape (K,).
        t (jnp.ndarray): Times from the window start in s, shape (M,).

    Returns:
        tuple: Positions, shape (M, 3), and rotations, shape (M, 3, 3).
    """
    c = controls(q0_pos, q0_rot, v0, x_pos, x_rot, h)
    return bezier.decode(c, h, jnp.minimum(t, h.sum()))


@jax.jit
@jax.vmap
def window_gap(q0_pos, q0_rot, v0, x_pos, x_rot, h, g_pos, g_rot, h_gt, t, mask):
    """Return the mean gap between a window curve and the GT window curve at masked times.

    Args:
        q0_pos (jnp.ndarray): Start position, shape (3,).
        q0_rot (jnp.ndarray): Start rotation, shape (3, 3).
        v0 (jnp.ndarray): Start velocity, shape (6,).
        x_pos (jnp.ndarray): Poses to test, shape (2K, 3).
        x_rot (jnp.ndarray): Rotations to test, shape (2K, 3, 3).
        h (jnp.ndarray): Durations to test, shape (K,).
        g_pos (jnp.ndarray): GT poses, shape (2K, 3).
        g_rot (jnp.ndarray): GT rotations, shape (2K, 3, 3).
        h_gt (jnp.ndarray): GT durations, shape (K,).
        t (jnp.ndarray): Times from the window start, shape (M,).
        mask (jnp.ndarray): Valid times, shape (M,).

    Returns:
        tuple: Mean position gap in mm and mean rotation gap in deg.
    """
    p, r = curve_points(q0_pos, q0_rot, v0, x_pos, x_rot, h, t)
    p_gt, r_gt = curve_points(q0_pos, q0_rot, v0, g_pos, g_rot, h_gt, t)
    dp = jnp.linalg.norm(p - p_gt, axis=-1)
    da = jnp.linalg.norm(jax.vmap(so3.log)(jnp.swapaxes(r_gt, -1, -2) @ r), axis=-1)
    w = mask / jnp.maximum(mask.sum(), 1)
    return (w * dp).sum() * 1e3, jnp.degrees((w * da).sum())


def oracle_loss(log_h, q0_pos, q0_rot, v0, x_pos, x_rot, g_pos, g_rot, h_gt, t, mask, pos_s, rot_s):
    """Return the smooth squared gap of one window curve to the GT curve, as a function of log h.

    Args:
        log_h (jnp.ndarray): Log durations, shape (K,).
        q0_pos (jnp.ndarray): Start position, shape (3,).
        q0_rot (jnp.ndarray): Start rotation, shape (3, 3).
        v0 (jnp.ndarray): Start velocity, shape (6,).
        x_pos (jnp.ndarray): Poses, shape (2K, 3).
        x_rot (jnp.ndarray): Rotations, shape (2K, 3, 3).
        g_pos (jnp.ndarray): GT poses, shape (2K, 3).
        g_rot (jnp.ndarray): GT rotations, shape (2K, 3, 3).
        h_gt (jnp.ndarray): GT durations, shape (K,).
        t (jnp.ndarray): Times from the window start, shape (M,).
        mask (jnp.ndarray): Valid times, shape (M,).
        pos_s (float): Position scale in m.
        rot_s (float): Rotation scale in rad.

    Returns:
        jnp.ndarray: Loss, shape ().
    """
    p, r = curve_points(q0_pos, q0_rot, v0, x_pos, x_rot, jnp.exp(log_h), t)
    p_gt, r_gt = curve_points(q0_pos, q0_rot, v0, g_pos, g_rot, h_gt, t)
    # 3 - tr(R_gt^T R) = 2 (1 - cos angle), about angle^2, and smooth at zero angle.
    rot2 = 3.0 - jnp.trace(jnp.swapaxes(r_gt, -1, -2) @ r, axis1=-2, axis2=-1)
    e = jnp.sum((p - p_gt) ** 2, -1) / pos_s**2 + rot2 / rot_s**2
    return (mask * e).sum() / jnp.maximum(mask.sum(), 1)


@partial(jax.jit, static_argnames="steps")
def fit_oracle(log_h0, args, lo, hi, pos_s, rot_s, steps=300, lr=0.02):
    """Fit log h of every window to the GT window curve with projected Adam.

    Args:
        log_h0 (jnp.ndarray): Start log durations, shape (n, K).
        args (tuple): Batched oracle_loss inputs from q0_pos to mask.
        lo (float): Lower bound of log h.
        hi (float): Upper bound of log h.
        pos_s (float): Position scale in m.
        rot_s (float): Rotation scale in rad.
        steps (int): Adam steps.
        lr (float): Adam step size.

    Returns:
        tuple: Fitted log h, shape (n, K), and final losses, shape (n,).
    """
    per_window = jax.vmap(oracle_loss, in_axes=(0,) * 11 + (None, None))
    total = lambda lh: per_window(lh, *args, pos_s, rot_s).sum()
    opt = optax.adam(lr)

    def step(carry, _):
        lh, s = carry
        u, s = opt.update(jax.grad(total)(lh), s)
        return (jnp.clip(optax.apply_updates(lh, u), lo, hi), s), None

    (lh, _), _ = jax.lax.scan(step, (log_h0, opt.init(log_h0)), None, length=steps)
    return lh, per_window(lh, *args, pos_s, rot_s)


@jax.jit
@jax.vmap
def replan_velocity(x_pos, x_rot, h):
    """Return the velocity at q_1 that the executor carries forward with m = 1, v = 3 (H_1 - q_1) / h_2.

    Args:
        x_pos (jnp.ndarray): Knot then handle positions, shape (2K, 3).
        x_rot (jnp.ndarray): Knot then handle rotations, shape (2K, 3, 3).
        h (jnp.ndarray): Segment durations in s, shape (K,).

    Returns:
        jnp.ndarray: Linear (m/s) and body angular (rad/s) velocity, shape (6,).
    """
    return 3.0 / h[1] * jnp.concatenate([x_pos[K] - x_pos[0], so3.log(x_rot[0].T @ x_rot[K])])


def grid(t_start, t_end, closed, n_max):
    """Return the 20 Hz command times of each window, picked as Executor.step does with a rest start.

    Args:
        t_start (np.ndarray): Window start times in s, shape (n,).
        t_end (np.ndarray): End times in s, shape (n,).
        closed (bool): Include a command at t_end.
        n_max (int): Number of time slots.

    Returns:
        tuple: Times from the window start, shape (n, n_max), and valid mask, shape (n, n_max).
    """
    first = np.ceil(t_start / CONTROL_DT - TOL)
    last = np.floor(t_end / CONTROL_DT + TOL) if closed else np.ceil(t_end / CONTROL_DT - TOL) - 1
    j = first[:, None] + np.arange(n_max)
    if (j[:, -1] < last).any():
        raise ValueError("n_max is too small for the command grid")
    # With a rest start, grid index 0 is the start pose and not a command.
    mask = (j <= last[:, None]) & (j >= 1)
    return CONTROL_DT * j - t_start[:, None], mask.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-run", type=Path, default=Path("checkpoints/h36_pose_full"))
    ap.add_argument("--timing-run", type=Path, default=Path("checkpoints/h36_timing_full"))
    ap.add_argument("--windows", default="data/robomimic/datasets/tool_hang/ph/windows_K3_c2.5_g5_h36.hdf5")
    ap.add_argument("--draws", type=int, default=8, help="Stage 1 samples per window")
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--qs", type=float, nargs="+", default=[0.5, 0.3], help="Stage 2 duration quantiles")
    ap.add_argument("--oracle-steps", type=int, default=300)
    ap.add_argument("--max-windows", type=int, default=0, help="0 = all val windows")
    ap.add_argument("--out", type=Path, default=Path("docs/tool_hang/h38_consistency"))
    args = ap.parse_args()

    if (args.timing_run / "stats.json").read_text() != (args.pose_run / "stats.json").read_text():
        raise SystemExit("the timing run has a different stats.json from the pose run")
    stats, val = wl.load_stats(args.pose_run / "stats.json", cls=ts.Stats)
    w = wl.load_windows(args.windows)
    _, va_idx = wl.split(w, val)
    if args.max_windows:
        va_idx = np.random.default_rng(0).choice(va_idx, min(args.max_windows, len(va_idx)), replace=False)
    sub = {k: v[va_idx] for k, v in w.items()}
    pose_model = PoseRFM(nnx.Rngs(params=0, dropout=0), dropout=0.0)
    load_params(pose_model, latest(args.pose_run))
    pose_model.eval()
    timing_model = TimingGripperNet(nnx.Rngs(params=0, dropout=0), dropout=0.0)
    load_params(timing_model, latest(args.timing_run))
    timing_model.eval()

    sample = jax.jit(lambda key, c: ts.sample(pose_model, ts.sample_prior(key, c.q0_pos, c.q0_rot, stats), c, stats,
                                              args.nfe))
    predict = jax.jit(lambda x, c, q: ts.predict_timing(timing_model, x, c, stats, q))

    cond, gt, tg = ts.make_cond(sub, stats), ts.target_poses(sub), ts.target_timing(sub)
    h_gt = np.exp(np.asarray(tg.log_h, float))
    grip_gt = np.asarray(tg.grip) > 0.5
    t_start = np.asarray(sub["t_start"], float)
    demo = np.asarray(sub["demo"])
    n = len(t_start)
    lo, hi = float(stats.log_h_min), float(stats.log_h_max)
    n_full = int(np.ceil(h_gt.sum(1).max() / CONTROL_DT)) + 2
    t_full, m_full = grid(t_start, t_start + h_gt.sum(1), True, n_full)
    v_gt = np.asarray(replan_velocity(gt.pos, gt.rot, jnp.asarray(h_gt, jnp.float32)))
    v0 = np.asarray(cond.v0, float)
    start = (cond.q0_pos, cond.q0_rot, cond.v0)
    print(f"{n} val windows from demos {sorted(set(demo.tolist()))}, {args.draws} Stage 1 draws, nfe {args.nfe}")

    def evaluate(x, h, grip=None):
        """Return the metrics of one combination as arrays of shape (n,) (gripper: mean accuracy per window)."""
        hj = jnp.asarray(h, jnp.float32)
        # Sized from the h of this call: val GT h and the top two-hot bin edge can exceed exp(stats.log_h_max).
        t_seg, m_seg = grid(t_start, t_start + h[:, 0], False, int(np.ceil(h[:, 0].max() / CONTROL_DT)) + 2)
        seg = window_gap(*start, x.pos, x.rot, hj, gt.pos, gt.rot, jnp.asarray(h_gt, jnp.float32), t_seg, m_seg)
        full = window_gap(*start, x.pos, x.rot, hj, gt.pos, gt.rot, jnp.asarray(h_gt, jnp.float32), t_full, m_full)
        dv = np.asarray(replan_velocity(x.pos, x.rot, hj)) - v_gt
        dh1 = np.abs(h[:, 0] - h_gt[:, 0]) / 3
        r = {"seg_mm": seg[0], "seg_deg": seg[1], "win_mm": full[0], "win_deg": full[1],
             "v_lin": np.linalg.norm(dv[:, :3], axis=1) * 1e3, "v_ang": np.degrees(np.linalg.norm(dv[:, 3:], axis=1)),
             "h_err": np.abs(h / h_gt - 1),
             "ratio_err": np.abs(np.diff(np.log(h), axis=1) - np.diff(np.log(h_gt), axis=1)),
             # H_0 moves along one geodesic from q_0, so its gap is |h_1 - h_1^gt| / 3 times the speed of v0.
             "H0_mm": dh1 * np.linalg.norm(v0[:, :3], axis=1) * 1e3,
             "H0_deg": np.degrees(dh1 * np.linalg.norm(v0[:, 3:], axis=1))}
        if grip is not None:
            r["grip_acc"] = np.mean((np.asarray(grip) > 0) == grip_gt, axis=1)
        return {k: np.asarray(v, float) for k, v in r.items()}

    def stack(rs):
        """Stack per-draw metric dicts into arrays of shape (draws, n, ...)."""
        return {k: np.stack([r[k] for r in rs]) for k in rs[0]}

    xs = [sample(jax.random.PRNGKey(d), cond) for d in range(args.draws)]
    gaps = [pose_gap(x, gt) for x in xs]
    print("Stage 1 gap to GT (median, mean over draws): "
          + " ".join(f"{k} {np.mean([g[k] for g in gaps]):.2f}" for k in gaps[0]))

    res = {"A": stack([evaluate(gt, h_gt)]), "C": stack([evaluate(x, h_gt) for x in xs])}
    h_oracle, rs = [], []
    for d, x in enumerate(xs):
        oargs = (*start, x.pos, x.rot, gt.pos, gt.rot, jnp.asarray(h_gt, jnp.float32), t_full, m_full)
        # Two starts per window, GT h and Stage 2 h (q 0.5); keep the lower loss.
        h_s2 = np.asarray(predict(x, cond, 0.5)[0], float)
        fits = [fit_oracle(jnp.log(jnp.asarray(h0, jnp.float32)), oargs, lo, hi, float(stats.pos_scale),
                           float(stats.rot_scale), steps=args.oracle_steps) for h0 in (h_gt, h_s2)]
        best = np.where((np.asarray(fits[0][1]) <= np.asarray(fits[1][1]))[:, None], fits[0][0], fits[1][0])
        h_oracle.append(np.exp(np.asarray(best, float)))
        rs.append(evaluate(x, h_oracle[-1]))
        print(f"oracle draw {d}: loss from GT h {np.median(fits[0][1]):.4f}, from Stage 2 h {np.median(fits[1][1]):.4f}")
    res["O"] = stack(rs)

    results = {}
    for q in args.qs:
        h, g = (np.asarray(a, float) for a in predict(gt, cond, q))
        r = dict(res, B=stack([evaluate(gt, h, g)]))
        hs, rs = [], []
        for x in xs:
            h, g = (np.asarray(a, float) for a in predict(x, cond, q))
            hs.append(h)
            rs.append(evaluate(x, h, g))
        r["D"] = stack(rs)
        r["spread"] = np.log(np.stack(hs)).std(0)
        results[q] = r
        report(r, q, demo)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out.with_suffix(".npz"), demo=demo, h_gt=h_gt, h_oracle=np.stack(h_oracle),
             **{f"q{q}_{c}_{k}": v for q, r in results.items() for c in COMBOS for k, v in r[c].items()})
    plot(results, args.out.with_suffix(".png"))
    print(f"\nsaved {args.out.with_suffix('.npz')} and {args.out.with_suffix('.png')}")


def cell(a):
    """Format the median and 90th percentile of an array, or '-' when it is missing."""
    return "-" if a is None else f"{np.median(a):7.3g} [{np.percentile(a, 90):7.3g}]"


ROWS = [("h rel err", "h_err", "BDO"), ("ratio err |dlog|", "ratio_err", "BDO"), ("H0 gap mm", "H0_mm", "BDO"),
        ("H0 gap deg", "H0_deg", "BDO"), ("v1 err mm/s", "v_lin", "BCDO"), ("v1 err deg/s", "v_ang", "BCDO"),
        ("seg 1 cmd mm", "seg_mm", "ABCDO"), ("seg 1 cmd deg", "seg_deg", "ABCDO"),
        ("window mm", "win_mm", "ABCDO"), ("window deg", "win_deg", "ABCDO")]


def report(r, q, demo):
    """Print the median [p90] table of all combinations and the per-demo medians for one quantile.

    Args:
        r (dict): Metrics by combination, arrays of shape (draws, n, ...).
        q (float): Stage 2 duration quantile.
        demo (np.ndarray): Demo of each window, shape (n,).

    Returns:
        None: Nothing.
    """
    print(f"\n=== q {q}: median [p90] over windows (and draws); A = GT poses + GT h, B = GT + S2 h, "
          "C = S1 + GT h, D = S1 + S2 h, O = S1 + oracle h")
    print(f"{'metric':18s}" + "".join(f"{c:>18s}" for c in COMBOS))
    for name, key, cs in ROWS:
        print(f"{name:18s}" + "".join(f"{cell(r[c][key] if c in cs else None):>18s}" for c in COMBOS))
    print(f"{'grip acc (mean)':18s}{'':18s}{np.mean(r['B']['grip_acc']):18.3f}{'':18s}"
          f"{np.mean(r['D']['grip_acc']):18.3f}")
    print(f"log h spread between draws (D, median): {np.median(r['spread']):.4f}")
    print(f"\nper demo (medians): {'h err B':>8s} {'h err D':>8s} {'ratio B':>8s} {'ratio D':>8s} "
          f"{'seg mm C':>9s} {'seg mm D':>9s} {'seg mm O':>9s} {'seg deg C':>9s} {'seg deg D':>9s} {'seg deg O':>9s}")
    for dm in sorted(set(demo.tolist())):
        s = demo == dm
        med = lambda c, k: np.median(r[c][k][:, s])
        print(f"demo {dm:<4d} ({s.sum():4d} w)  {med('B', 'h_err'):8.3f} {med('D', 'h_err'):8.3f} "
              f"{med('B', 'ratio_err'):8.3f} {med('D', 'ratio_err'):8.3f} "
              + " ".join(f"{med(c, 'seg_mm'):9.2f}" for c in "CDO") + " "
              + " ".join(f"{med(c, 'seg_deg'):9.2f}" for c in "CDO"))


def plot(results, path):
    """Plot CDFs of the timing errors and bars of the segment 1 command gaps.

    Args:
        results (dict): Metrics by quantile, then by combination.
        path (Path): Output image path.

    Returns:
        None: Nothing.
    """
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    styles = dict(zip(sorted(results, reverse=True), ["-", "--", ":"]))
    cdf_panels = [(ax[0, 0], "h_err", "BDO", "|h / h_gt - 1|", "Duration error (h_1..h_3)"),
                  (ax[0, 1], "ratio_err", "BDO", "|Δ log(h_k / h_k+1)|", "Duration-ratio error"),
                  (ax[0, 2], "v_lin", "BCDO", "mm/s", "Replan velocity error at q_1 (linear)")]
    for a, key, cs, xl, title in cdf_panels:
        for c in cs:
            for q, ls in styles.items():
                if c in "CO" and q != max(results):
                    continue  # C and O do not depend on q
                v = np.sort(results[q][c][key].ravel())
                lab = c if c in "CO" else f"{c}, q {q}"
                a.plot(v, np.linspace(0, 1, len(v)), ls, color=COLORS[c], lw=2, label=lab)
        a.set_xscale("log")
        a.set(xlabel=xl, ylabel="fraction of windows", title=title)
        a.legend(frameon=False, fontsize=8)
    q0 = max(results)
    bar_panels = [(ax[1, 0], "seg_mm", "mm", "Segment 1 commands vs GT (position)"),
                  (ax[1, 1], "seg_deg", "deg", "Segment 1 commands vs GT (rotation)"),
                  (ax[1, 2], "win_mm", "mm", "Whole window on GT grid (position)")]
    for a, key, yl, title in bar_panels:
        med = [np.median(results[q0][c][key]) for c in COMBOS]
        p90 = [np.percentile(results[q0][c][key], 90) for c in COMBOS]
        a.bar(list(COMBOS), med, color=[COLORS[c] for c in COMBOS], width=0.6)
        a.errorbar(list(COMBOS), med, yerr=[np.zeros(5), np.subtract(p90, med)], fmt="none", ecolor="#555", capsize=3)
        for i, m in enumerate(med):
            a.text(i, m, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
        a.set(ylabel=f"{yl} (median, bar to p90)", title=f"{title}, q {q0}")
    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.2)
    fig.suptitle("H38: A = GT poses + GT h, B = GT + Stage 2 h, C = S1 + GT h, D = S1 + Stage 2 h, O = S1 + oracle h")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
