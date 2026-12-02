"""H42: log the durations, duration ratios, start velocities and first-segment handles of every policy call in joint RFM
rollouts, to test whether the independent log h of H41 cause the far-off episodes. --v0-cap and --ratio-cap test a fix
without training.

Run from the repo root (on the machine with the joint windows file):
    uv run python scripts/diagnose_joint_durations.py --run checkpoints/h41_joint --step 1254000
    uv run python scripts/diagnose_joint_durations.py --run checkpoints/h41_joint --step 1254000 --v0-cap 0.99
    uv run python scripts/diagnose_joint_durations.py --run checkpoints/h41_joint --step 1254000 --ratio-cap 2
With the same --n-test, --n-envs and --seed as eval_joint.py, the test episodes get the same policy keys as the eval.
"""

import argparse
from pathlib import Path

import h5py
import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bezier_rfm.eval.rollout import rollout
from bezier_rfm.fitting.bezier import segment_controls
from bezier_rfm.policy.joint_executor import JointExecutor
from eval import ROOT, tracking_gap
from eval_joint import load_policy_model, make_policy

# Per-call fields, in the order of LoggingExecutor.calls rows (after the 3 durations).
FIELDS = ("cross_raw", "cross", "rho_max", "v_lin", "v_ang", "h0_mm", "p2_mm", "knot_mm", "v_lin_out")
EXECUTORS = []


def cap_ratios(h, h_before, r):
    """Clip each duration to within a factor r of the duration before it.

    Args:
        h (np.ndarray): Window durations in s, shape (K,).
        h_before (float): Duration that sets v0 for this window (the last handover), or None at the first call.
        r (float): Largest allowed ratio.

    Returns:
        np.ndarray: Clipped durations in s, shape (K,).
    """
    h, prev = h.copy(), h_before
    for k in range(len(h)):
        if prev is not None:
            h[k] = np.clip(h[k], prev / r, prev * r)
        prev = h[k]
    return h


def cap_norm(v, cap):
    """Scale a vector down to norm cap if it is longer.

    Args:
        v (np.ndarray): Vector, shape (3,).
        cap (float): Largest norm.

    Returns:
        np.ndarray: Vector, shape (3,).
    """
    n = np.linalg.norm(v)
    return v * (cap / n) if n > cap else v


class LoggingExecutor(JointExecutor):
    """JointExecutor that logs one row per call and can cap the duration ratios and the handed-over velocity."""

    ratio_cap = None  # float, set by main
    v0_cap = None  # (linear m/s, angular rad/s), set by main

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.h_hand = None
        self.calls = []
        # rollout() creates the executors in job order and keeps them in the main process.
        EXECUTORS.append(self)

    def step(self, window, last=False):
        """Execute one window as JointExecutor does, with the optional caps, and log the call.

        Args:
            window (dict): Joint executor window (see joint.executor_window).
            last (bool): Execute the whole window and close the end time.

        Returns:
            tuple: Command indices (M,) and absolute actions (M, 7).
        """
        # executor_window stores z = log sum h and logits = log h, so h = exp(logits).
        h = np.exp(window["logits"])
        # In training, h_1 of a window equals the duration that set its v0, so cross = 1 there.
        cross_raw = np.nan if self.h_hand is None else h[0] / self.h_hand
        if self.ratio_cap is not None:
            h = cap_ratios(h, self.h_hand, self.ratio_cap)
            window = {**window, "logits": np.log(h), "z": np.log(h.sum())}
        v_in = self.v.copy()
        out = super().step(window, last)
        c = self.log[-1]["controls"]
        pos, _ = segment_controls(c, h)
        pos = np.asarray(pos)
        cross = np.nan if self.h_hand is None else h[0] / self.h_hand
        rho = h[1:] / h[:-1]
        self.calls.append(np.r_[h, cross_raw, cross, np.max(np.maximum(rho, 1 / rho)), np.linalg.norm(v_in[:3]),
                                np.linalg.norm(v_in[3:]), 1e3 * np.linalg.norm(pos[0, 1] - pos[0, 0]),
                                1e3 * np.linalg.norm(pos[0, 2] - pos[0, 3]),
                                1e3 * np.linalg.norm(c.q_pos[1] - c.q_pos[0]), np.linalg.norm(self.v[:3])])
        k = len(h) if last else self.m
        self.h_hand = h[k] if k < len(h) else h[-1]
        if self.v0_cap is not None:
            self.v = np.r_[cap_norm(self.v[:3], self.v0_cap[0]), cap_norm(self.v[3:], self.v0_cap[1])]
        return out


def window_reference(path):
    """Compute the per-window reference values of the training windows.

    Args:
        path (Path): Window HDF5 file.

    Returns:
        dict: rho_max, v_lin, v_ang, h0_mm, knot_mm, each shape (W,).
    """
    with h5py.File(path, "r") as f:
        h, v0, q = f["windows/h"][()], f["windows/v0"][()], f["windows/q_pos"][:, :2]
    rho = h[:, 1:] / h[:, :-1]
    v_lin = np.linalg.norm(v0[:, :3], axis=1)
    return {"rho_max": np.max(np.maximum(rho, 1 / rho), 1), "v_lin": v_lin, "v_ang": np.linalg.norm(v0[:, 3:], axis=1),
            "h0_mm": 1e3 * h[:, 0] / 3 * v_lin, "knot_mm": 1e3 * np.linalg.norm(q[:, 1] - q[:, 0], axis=1)}


def quantiles(a):
    """Format the median, p90, p99 and max of finite values.

    Args:
        a (np.ndarray): Values, shape (N,).

    Returns:
        str: One table cell.
    """
    a = a[np.isfinite(a)]
    if not len(a):
        return f"{'-':>32}"
    return " ".join(f"{v:7.3g}" for v in np.quantile(a, [0.5, 0.9, 0.99, 1.0])) + f" ({len(a)})"


def plot(out, ref, calls, ep, rel, far, gaps, first_far):
    """Plot CDFs of the call values by group and the far-off episodes aligned at their first far step.

    Args:
        out (Path): PNG path.
        ref (dict): Training window values (window_reference).
        calls (dict): Per-call arrays by field, each shape (C,).
        ep (np.ndarray): Episode index of each call, shape (C,).
        rel (np.ndarray): Call index relative to the call of the first far step (far episodes), shape (C,).
        far (np.ndarray): Far-off flag per episode, shape (E,).
        gaps (list): Position gap in mm per episode, each shape (S,).
        first_far (np.ndarray): First far step per episode (-1 if none), shape (E,).

    Returns:
        None: Nothing.
    """
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    normal, pre = ~far[ep], far[ep] & (rel <= 0) & (rel >= -3)
    for a, key, label in zip(ax[0], ("cross_raw", "rho_max", "h0_mm"),
                             ("h_1 new (before caps) / h handover old", "max ratio of neighbour h in a window", "|H_0 - q_0| (mm)")):
        groups = [("normal episodes", calls[key][normal]), ("far: last 4 calls to the event", calls[key][pre])]
        if key in ref:
            groups.insert(0, ("training windows", ref[key]))
        for name, v in groups:
            v = np.sort(v[np.isfinite(v)])
            if len(v):
                a.plot(v, np.arange(1, len(v) + 1) / len(v), label=name)
        if key == "cross_raw":
            a.axvline(1, color="k", lw=0.8, ls=":", label="training (always 1)")
        a.set_xscale("log")
        a.set_xlabel(label)
        a.set_ylabel("CDF")
        a.legend(fontsize=8)
    for e in np.flatnonzero(far):
        m = ep == e
        ax[1, 0].plot(rel[m], calls["cross_raw"][m], ".-", lw=0.8)
        ax[1, 1].plot(rel[m], calls["h0_mm"][m], ".-", lw=0.8)
        ax[1, 2].plot(np.arange(len(gaps[e])) - first_far[e], gaps[e], lw=0.8)
    for a, label in zip(ax[1], ("h_1 new / h handover old", "|H_0 - q_0| (mm)", "position gap (mm)")):
        a.set_yscale("log")
        a.set_ylabel(label)
        a.axvline(0, color="k", lw=0.8, ls=":")
    ax[1, 0].set_xlabel("call, relative to the call of the first far step")
    ax[1, 1].set_xlabel("call, relative to the call of the first far step")
    ax[1, 2].set_xlabel("step, relative to the first far step")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="joint run directory")
    ap.add_argument("--step", type=int, help="checkpoint step (default: the latest)")
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=50, help="test env seeds from --test-seed")
    ap.add_argument("--test-seed", type=int, default=100000)
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--n-envs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--far-mm", type=float, default=225.0, help="position gap that marks a far-off episode")
    ap.add_argument("--windows", type=Path, help="training windows for the reference (default: the run's windows)")
    ap.add_argument("--v0-cap", type=float, help="cap |v0| (linear and angular) at this quantile of the training windows")
    ap.add_argument("--ratio-cap", type=float, help="clip each h to within this factor of the h before it")
    ap.add_argument("--source", type=Path, default=ROOT / "low_dim_v15.hdf5", help="demos with the MuJoCo models")
    ap.add_argument("--demos-file", type=Path, default=ROOT / "low_dim_abs_q0start.hdf5", help="env_args source")
    ap.add_argument("--out", type=Path, help="npz path (default: docs/tool_hang/h42/<run>_<step>_<variant>.npz)")
    args = ap.parse_args()

    cfg, stats, model, step = load_policy_model(args.run, args.step)
    ref = window_reference(args.windows or Path(cfg["windows"]))
    parts = []
    if args.v0_cap is not None:
        LoggingExecutor.v0_cap = (np.quantile(ref["v_lin"], args.v0_cap), np.quantile(ref["v_ang"], args.v0_cap))
        parts.append(f"v0cap{args.v0_cap:g}")
        print(f"v0 cap: {LoggingExecutor.v0_cap[0]:.3f} m/s, {LoggingExecutor.v0_cap[1]:.3f} rad/s", flush=True)
    if args.ratio_cap is not None:
        LoggingExecutor.ratio_cap = args.ratio_cap
        parts.append(f"ratiocap{args.ratio_cap:g}")
    variant = "_".join(parts) or "base"
    out = args.out or Path("docs/tool_hang/h42") / f"{args.run.name}_{step}_{variant}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.demos_file, "r") as d:
        env_args = d["data"].attrs["env_args"]

    policy, _ = make_policy(model, stats, args.nfe, jax.random.PRNGKey(args.seed))
    jobs = [{"demo": args.test_seed + i, "kind": "test"} for i in range(args.n_test)]
    results = rollout(env_args, str(args.source), jobs, policy, n_envs=args.n_envs, batch_size=args.n_envs,
                      max_steps=args.max_steps, stop_on_success=True, m=1, rest_start=cfg["rest_start"],
                      executor_cls=LoggingExecutor)
    if len(EXECUTORS) != len(jobs):
        raise RuntimeError("expected one executor per job")

    gaps = [tracking_gap(r)[0] for r in results]
    success = np.array([r["success"] for r in results])
    far = np.array([g.max() > args.far_mm for g in gaps])
    rows, ep, rel, first_far = [], [], [], np.full(len(jobs), -1)
    for e, (ex, r, g) in enumerate(zip(EXECUTORS, results, gaps)):
        rows.append(np.array(ex.calls))
        ep.append(np.full(len(ex.calls), e))
        # Index of the call whose commands hold the first far step (0 for every call of a normal episode).
        event = 0
        if far[e]:
            first_far[e] = int(np.argmax(g > args.far_mm))
            event = int(np.searchsorted(r["call_steps"], first_far[e], side="right")) - 1
        rel.append(np.arange(len(ex.calls)) - event if far[e] else np.full(len(ex.calls), 10 ** 6))
    rows, ep, rel = np.concatenate(rows), np.concatenate(ep), np.concatenate(rel)
    calls = {"h": rows[:, :3], **{k: rows[:, 3 + i] for i, k in enumerate(FIELDS)}}

    print(f"\nstep {step}, {variant}: success {success.mean():.2f} ({success.sum()}/{len(jobs)}), far-off {far.sum()}, "
          f"success without far-off {success[~far].mean():.2f} ({success[~far].sum()}/{(~far).sum()})")
    print("\nfar-off episodes (values of the call that holds the first far step, and the largest of the 3 calls before):")
    print(f"{'seed':>7} {'step':>5} {'call':>5} {'h (s)':>20} {'cross':>7} {'cross-3':>7} {'|v0| m/s':>8} "
          f"{'H0 mm':>8} {'H0-3 mm':>8} {'P2 mm':>8}")
    for e in np.flatnonzero(far):
        m = ep == e
        i = np.flatnonzero(m & (rel == 0))[0]
        before = m & (rel < 0) & (rel >= -3)
        mx = lambda k: np.nanmax(calls[k][before]) if before.any() else np.nan
        print(f"{jobs[e]['demo']:>7} {first_far[e]:>5} {i - np.flatnonzero(m)[0]:>5} "
              f"{np.array2string(calls['h'][i], precision=3):>20} {calls['cross'][i]:7.3g} {mx('cross'):7.3g} "
              f"{calls['v_lin'][i]:8.3g} {calls['h0_mm'][i]:8.3g} {mx('h0_mm'):8.3g} {calls['p2_mm'][i]:8.3g}")
    normal, pre = ~far[ep], far[ep] & (rel <= 0) & (rel >= -3)
    print(f"\n{'quantity':>10} {'group':>16} {'median     p90     p99     max (n)':>36}")
    for k in FIELDS:
        for name, v in (("training", ref.get(k)), ("normal calls", calls[k][normal]), ("far, last 4", calls[k][pre])):
            if v is not None:
                print(f"{k:>10} {name:>16} {quantiles(v)}")

    np.savez(out, h=calls["h"], ep=ep, rel=rel, far=far, success=success, first_far=first_far,
             seeds=np.array([j["demo"] for j in jobs]), gap_max=np.array([g.max() for g in gaps]),
             **{k: calls[k] for k in FIELDS}, **{f"ref_{k}": v for k, v in ref.items()},
             v0_cap=np.array(LoggingExecutor.v0_cap if args.v0_cap is not None else [np.nan, np.nan]),
             ratio_cap=np.float64(args.ratio_cap if args.ratio_cap is not None else np.nan), step=step)
    plot(out.with_suffix(".png"), ref, calls, ep, rel, far, gaps, first_far)
    print(f"\nwrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
