"""Parameter budget of the chained local tau0 = 0 windows in the Table 1 form (median pose+timing scalars/s and segments/s
per demo), from the speed clock alone (no fit). The calls are chained as in fit_local_windows.py --pack-chained.

Budget of one call: the executed chunk is the first m segments of the window. With q_0 given (the current command), it needs
the knots q_1 .. q_m, the outgoing handles H_0 .. H_{m-1} and the incoming handle of q_m, which is 2m + 1 poses (6 scalars
each), plus m durations: 13 m + 6 scalars. The whole window (what the policy outputs) is 2K poses plus K durations: 13 K.

Run from the repo root:
    uv run python scripts/local_budget.py --c 1.5 --k 4 --m 3                       # all demos
    uv run python scripts/local_budget.py --c 1.8 1.5 --k 4 --m 3 --demos demo_0    # a c sweep on one demo
    uv run python scripts/local_budget.py --fits-dir data/robomimic/datasets/tool_hang/ph/local_tau0_c1.5_k4 --c 1.5 --k 4 --m 3
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from bezier_rfm.fitting import CONTROL_DT
from bezier_rfm.fitting.local_windows import MAX_STEPS, load_demo


def chained_calls(n_plan, n_real):
    """Return the anchors of the chained calls of one demo, as fit_local_windows.py --pack-chained chains them.

    Args:
        n_plan (np.ndarray): Executed steps of the window at each anchor 0 .. L - 2, shape (L - 1,).
        n_real (int): Raw length L.

    Returns:
        list: Anchor rows of the calls.
    """
    anchors, i = [], 0
    while i <= n_real - 2:
        anchors.append(i)
        i += min(int(n_plan[i]), n_real - i)
    if i < n_real and n_real - 2 not in anchors:
        # The last raw action comes from window L - 2 (no anchor starts at L - 1).
        anchors.append(n_real - 2)
    return anchors


def clock_n_plan(s, n_real, m):
    """Return the executed steps of the window at every anchor from the speed clock.

    Args:
        s (np.ndarray): Clock of the augmented actions, shape (A,).
        n_real (int): Raw length L.
        m (int): Executed segments per window.

    Returns:
        np.ndarray: Executed steps per anchor 0 .. L - 2, shape (L - 1,).
    """
    t_aug = CONTROL_DT * np.arange(len(s))
    # Knot m of the window at anchor i is m clock ticks after the anchor.
    t_m = np.array([np.interp(s[i] + m, s, t_aug) - t_aug[i] for i in range(n_real - 1)])
    return np.clip(np.floor(t_m / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)


def main():
    root = Path("data/robomimic/datasets/tool_hang/ph")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actions", type=Path, default=root / "low_dim_abs.hdf5")
    ap.add_argument("--rest-start", type=Path, default=root / "low_dim_abs_q0start.hdf5")
    ap.add_argument("--c", type=float, nargs="+", default=[1.5])
    ap.add_argument("--k", type=int, default=4, help="Segments per window")
    ap.add_argument("--m", type=int, default=3, help="Executed segments per window, 1 <= m < k")
    ap.add_argument("--h-min", type=float, default=0.10)
    ap.add_argument("--demos", nargs="+", default=["all"], help='Demonstration names, or "all"')
    ap.add_argument("--fits-dir", type=Path, help="Also check the chained calls against the tau of these window files")
    ap.add_argument("--out-json", type=Path, help="Write the summary rows here")
    args = ap.parse_args()
    if not 1 <= args.m < args.k:
        ap.error("--m must be in 1 .. k - 1")
    if args.demos == ["all"]:
        with h5py.File(args.actions, "r") as f:
            args.demos = sorted(f["data"].keys(), key=lambda key: int(key.split("_")[1]))

    rows = []
    for c in args.c:
        seg_rates, exec_rates, win_rates, steps = [], [], [], []
        mismatch = []
        for name in args.demos:
            _, s, n_real, _ = load_demo(str(args.actions), str(args.rest_start), name, c, args.k, args.h_min)
            n_plan = clock_n_plan(s, n_real, args.m)
            calls = chained_calls(n_plan, n_real)
            dur = CONTROL_DT * n_real
            seg_rates.append(args.m * len(calls) / dur)
            exec_rates.append((13 * args.m + 6) * len(calls) / dur)
            win_rates.append(13 * args.k * len(calls) / dur)
            steps.append(n_real / len(calls))
            if args.fits_dir is not None and (args.fits_dir / f"{name}.hdf5").exists():
                with h5py.File(args.fits_dir / f"{name}.hdf5", "r") as f:
                    tau = f["tau"][()]
                n_file = np.clip(np.floor(tau[:, 1 + 2 * args.m] / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
                mismatch.append((name, int(np.sum(n_file != n_plan)), chained_calls(n_file, n_real) == calls))
        row = {"c": c, "k": args.k, "m": args.m, "h_min": args.h_min, "demos": len(args.demos),
               "seg_per_s_med": float(np.median(seg_rates)), "exec_scal_med": float(np.median(exec_rates)),
               "window_scal_med": float(np.median(win_rates)), "steps_per_call_med": float(np.median(steps))}
        rows.append(row)
        print(f"c {c:g}, K {args.k}, m {args.m}: {row['seg_per_s_med']:.2f} seg/s, {row['exec_scal_med']:.1f} executed scal/s, "
              f"{row['window_scal_med']:.1f} window scal/s, {row['steps_per_call_med']:.2f} steps/call (medians over "
              f"{len(args.demos)} demos; raw 20 Hz 6D = 120.0 scal/s)")
        for name, n_bad, same in mismatch:
            print(f"  {name}: {n_bad} anchors with clock steps != file steps; chained calls equal: {same}")
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(rows, indent=1))
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
