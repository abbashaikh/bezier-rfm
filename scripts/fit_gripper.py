"""H40: fit the Tool Hang gripper command as a 1D cubic Bézier channel on fixed pose knot times, and check its switches.

Run from the repo root:
    uv run python scripts/fit_gripper.py
It fits two targets (raw ±1 commands, and a tanh ramp around each switch) on
  - all 200 demos of the single-grid rest-start c = 2.5 fits (the H34.2 replay file), and
  - the 10-demo, 5-grid rest-start pilot fits with brake tail,
prints the switch-time and chatter statistics, saves them to an npz, and writes one replay file per target
(the H34.2 pose columns with the gripper column replaced by the thresholded spline).
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

CONTROL_DT = 0.05
TARGETS = ("raw", "tanh")
MATCH_WINDOW = 10  # command steps; a raw switch with no same-direction spline switch this close is missed


def parse_h(value):
    """Return segment durations stored as an array or as its printed string.

    Args:
        value (np.ndarray | str): Stored h attribute.

    Returns:
        np.ndarray: Segment durations in s, shape (K,).
    """
    return np.array(value.strip("[]").split(), float) if isinstance(value, str) else np.asarray(value, float)


def design(h, t):
    """Return the matrix that maps the gripper controls (g_0..g_K, G_0..G_K) to the channel values at times t.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Times relative to knot 0, in [0, sum(h)], shape (M,).

    Returns:
        np.ndarray: Design matrix, shape (M, 2 (K + 1)).
    """
    k_seg = len(h)
    tau = np.concatenate([[0.0], np.cumsum(h)])
    k = np.clip(np.searchsorted(tau, t, side="right") - 1, 0, k_seg - 1)
    u = np.clip((t - tau[k]) / h[k], 0.0, 1.0)
    # Same C1 rule as the poses: rho_k = h_k / h_{k+1}, with h_K := h_{K-1}, and P2 = g_{k+1} - rho_k (G_{k+1} - g_{k+1}).
    rho = h / np.concatenate([h[1:], h[-1:]])
    b = np.stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u**2 * (1 - u), u**3], axis=1)
    a = np.zeros((len(t), 2 * (k_seg + 1)))
    rows = np.arange(len(t))
    g, big_g = k, k_seg + 1 + k
    a[rows, g] += b[:, 0]
    a[rows, big_g] += b[:, 1]
    a[rows, g + 1] += b[:, 2] * (1 + rho[k]) + b[:, 3]
    a[rows, big_g + 1] += -b[:, 2] * rho[k]
    return a


def ramp(command, t, sigma):
    """Return the raw ±1 commands smoothed with a tanh step around each switch.

    Args:
        command (np.ndarray): Raw gripper commands, shape (M,).
        t (np.ndarray): Command times in s, shape (M,).
        sigma (float): tanh time scale in s.

    Returns:
        np.ndarray: Smoothed target, shape (M,).
    """
    out = np.full(len(t), command[0], float)
    for j in np.flatnonzero(np.diff(command)) + 1:
        # The switch sits halfway between the last old command and the first new one.
        t_s = 0.5 * (t[j - 1] + t[j])
        out += (command[j] - command[j - 1]) * 0.5 * (1 + np.tanh((t - t_s) / sigma))
    return out


def fit_channel(h, t, target):
    """Fit the gripper controls by linear least squares.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Target times relative to knot 0, shape (M,).
        target (np.ndarray): Target values, shape (M,).

    Returns:
        np.ndarray: Controls (g_0..g_K, G_0..G_K), shape (2 (K + 1),).
    """
    return np.linalg.lstsq(design(h, t), target, rcond=None)[0]


def switches(command):
    """Return the switch indices and directions of a ±1 command sequence.

    Args:
        command (np.ndarray): Commands, shape (M,).

    Returns:
        tuple: Index of the first new command, shape (S,), and direction (+1 close, -1 open), shape (S,).
    """
    j = np.flatnonzero(np.diff(command)) + 1
    return j, np.sign(command[j] - command[j - 1])


def compare(raw, spline):
    """Match each raw switch to the nearest unused same-direction spline switch.

    Args:
        raw (np.ndarray): Raw ±1 commands, shape (M,).
        spline (np.ndarray): Thresholded spline commands, shape (M,).

    Returns:
        tuple: Raw switch indices (S,), timing errors in steps (S,), NaN if missed, and the extra spline switch count.
    """
    j_raw, d_raw = switches(raw)
    j_hat, d_hat = switches(spline)
    used = np.zeros(len(j_hat), bool)
    err = np.full(len(j_raw), np.nan)
    for i, (j, d) in enumerate(zip(j_raw, d_raw)):
        free = np.flatnonzero(~used & (d_hat == d) & (np.abs(j_hat - j) <= MATCH_WINDOW))
        if len(free):
            best = free[np.argmin(np.abs(j_hat[free] - j))]
            used[best] = True
            err[i] = j_hat[best] - j
    return j_raw, err, int((~used).sum())


def demo_stats(h, t_fit, raw_fit, t_eval, raw_eval, sigma):
    """Fit both targets for one fit and check the thresholded switches on the real commands.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t_fit (np.ndarray): Fit times relative to knot 0, shape (M,).
        raw_fit (np.ndarray): Raw commands at t_fit, shape (M,).
        t_eval (np.ndarray): Times of the real commands relative to knot 0, shape (E,).
        raw_eval (np.ndarray): Raw commands at t_eval, shape (E,).
        sigma (float): tanh time scale in s.

    Returns:
        dict: Per target: controls, spline values and thresholded commands at t_eval, switch indices, errors, extra count,
            and the duration of the segment that holds each raw switch.
    """
    tau = np.concatenate([[0.0], np.cumsum(h)])
    out = {}
    for name in TARGETS:
        target = raw_fit if name == "raw" else ramp(raw_fit, t_fit, sigma)
        x = fit_channel(h, t_fit, target)
        g = design(h, t_eval) @ x
        hat = np.where(g > 0, 1.0, -1.0)
        j_raw, err, extra = compare(raw_eval, hat)
        seg = np.clip(np.searchsorted(tau, t_eval[j_raw], side="right") - 1, 0, len(h) - 1)
        out[name] = {"x": x, "g": g, "hat": hat, "j": j_raw, "err": err, "extra": extra, "h_switch": h[seg]}
    return out


def single_grid(path, sigma):
    """Fit all demos of a single-grid rest-start replay file (t0 = 0, actions[i] at t = 0.05 (i + 1)).

    Args:
        path (Path): Replay file of fit_knots.py (data/<demo>/actions and data/<demo>/bezier).
        sigma (float): tanh time scale in s.

    Returns:
        dict: demo name -> (stats dict of demo_stats, h).
    """
    results = {}
    with h5py.File(path, "r") as f:
        data = f["data"]
        for name in sorted(data.keys(), key=lambda n: int(n.split("_")[1])):
            raw = data[f"{name}/actions"][:, 6]
            h = parse_h(data[f"{name}/bezier"].attrs["h"])
            t = CONTROL_DT * np.arange(1, len(raw) + 1)
            results[name] = (demo_stats(h, t, raw, t, raw, sigma), h)
    return results


def pilot_grids(fit_dir, sigma):
    """Fit all demos and grids of a rest-start fit directory with brake tail.

    Args:
        fit_dir (Path): Directory of <demo>_g<i>.hdf5 files of fit_knots.py --grids.
        sigma (float): tanh time scale in s.

    Returns:
        dict: file stem -> (stats dict of demo_stats, h).
    """
    results = {}
    for path in sorted(fit_dir.glob("*_g*.hdf5")):
        with h5py.File(path, "r") as g:
            h, t0, n_real = g["h"][:], float(g.attrs["t0"]), int(g.attrs["n_real"])
            command = g["targets"][:, 6]
        t = CONTROL_DT * np.arange(len(command)) - t0
        # Fit on the commands inside the spline (row 0 is the start pose, not a command); the tail rows are included,
        # as the windows cover them. Switches are checked on the real commands only.
        fit_rows = np.flatnonzero((np.arange(len(command)) >= 1) & (t >= 0) & (t <= h.sum() + 1e-9))
        eval_rows = fit_rows[fit_rows <= n_real]
        results[path.stem] = (demo_stats(h, t[fit_rows], command[fit_rows], t[eval_rows], command[eval_rows], sigma), h)
    return results


def summarize(label, results):
    """Print the switch-time and chatter statistics of one fit set.

    Args:
        label (str): Name of the fit set.
        results (dict): Output of single_grid or pilot_grids.

    Returns:
        dict: Per target, the concatenated arrays err, h_switch, extra per fit.
    """
    summary = {}
    for name in TARGETS:
        err = np.concatenate([r[name]["err"] for r, _ in results.values()])
        h_sw = np.concatenate([r[name]["h_switch"] for r, _ in results.values()])
        extra = np.array([r[name]["extra"] for r, _ in results.values()])
        # |g| at the last old and first new command of each raw switch: how far a switch-adjacent command is from flipping.
        margin = np.concatenate([np.abs(r[name]["g"][np.r_[r[name]["j"] - 1, r[name]["j"]]]) for r, _ in results.values()])
        hit = err[~np.isnan(err)]
        counts = {int(e): int((hit == e).sum()) for e in np.unique(hit)}
        print(f"{label} [{name}]: {len(results)} fits, {len(err)} switches, missed {int(np.isnan(err).sum())}, "
              f"|err| mean {np.abs(hit).mean():.2f} steps, max {np.abs(hit).max():.0f}, err counts {counts}; "
              f"fits with extra crossings {int((extra > 0).sum())}, extra total {int(extra.sum())}; "
              f"switch segment h median {np.median(h_sw):.3f} s; switch margin |g| min {margin.min():.3f}, "
              f"p5 {np.percentile(margin, 5):.3f}, median {np.median(margin):.3f}")
        summary[name] = {"err": err, "h_switch": h_sw, "extra": extra, "margin": margin}
    return summary


def write_replay(source, out, results, name):
    """Copy a replay file and replace its gripper column by the thresholded spline.

    Args:
        source (Path): Replay file whose pose columns are kept.
        out (Path): New replay file.
        results (dict): Output of single_grid for the same file.
        name (str): Target name.

    Returns:
        None: Nothing.
    """
    with h5py.File(source, "r") as f, h5py.File(out, "w") as g:
        f.copy("data", g)
        g["data"].attrs["gripper_spline"] = json.dumps({"target": name, "source": str(source)})
        for demo, (stats, _) in results.items():
            actions = g[f"data/{demo}/actions"]
            a = actions[:]
            a[:, 6] = stats[name]["hat"]
            actions[...] = a
            g[f"data/{demo}/bezier"].create_dataset("grip_controls", data=stats[name]["x"])


def main():
    """Fit, summarize, save the statistics, and write the replay files.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", type=Path, default=root / "bezier_h34_rest_c2.5_S.hdf5")
    parser.add_argument("--pilot", type=Path, default=root / "fits_c2.50_g5_rest_pilot")
    parser.add_argument("--sigma", type=float, default=0.05, help="tanh time scale of the smoothed target (s)")
    parser.add_argument("--out", type=Path, default=Path("docs/tool_hang/h40/h40_offline.npz"))
    parser.add_argument("--replay-dir", type=Path, default=root)
    parser.add_argument("--grids-only", action="store_true",
                        help="Only fit --pilot (for example the full 5-grid fits); no single-grid set, example, or replay files")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.grids_only:
        saved = {}
        for name, arrays in summarize(args.pilot.name, pilot_grids(args.pilot, args.sigma)).items():
            saved.update({f"pilot_{name}_{key}": value for key, value in arrays.items()})
        np.savez_compressed(args.out, sigma=args.sigma, fit_dir=str(args.pilot), **saved)
        print(f"Wrote {args.out}")
        return
    single = single_grid(args.single, args.sigma)
    pilot = pilot_grids(args.pilot, args.sigma)
    saved = {}
    for label, results in (("single", single), ("pilot", pilot)):
        for name, arrays in summarize(label, results).items():
            saved.update({f"{label}_{name}_{key}": value for key, value in arrays.items()})
    # One example for the plot (first single-grid demo): raw commands, spline values of both targets, knot times.
    first = next(iter(single))
    stats, h = single[first]
    saved["single_example_tau"] = np.concatenate([[0.0], np.cumsum(h)])
    for name in TARGETS:
        saved[f"single_example_g_{name}"] = stats[name]["g"]
    with h5py.File(args.single, "r") as f:
        saved["single_example_raw"] = f[f"data/{first}/actions"][:, 6]
    saved["single_example_t"] = CONTROL_DT * np.arange(1, len(saved["single_example_raw"]) + 1)
    np.savez_compressed(args.out, sigma=args.sigma, example_demo=first, **saved)
    print(f"Wrote {args.out}")
    for name in TARGETS:
        out = args.replay_dir / f"bezier_h40_rest_c2.5_S_grip_{name}.hdf5"
        write_replay(args.single, out, single, name)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
