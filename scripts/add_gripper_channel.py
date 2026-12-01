"""Copy a windows file of build_dataset.py (rest-start fits with brake tail) and add the spline gripper channel of H40.

Run from the repo root:
    uv run python scripts/add_gripper_channel.py \
        --windows data/robomimic/datasets/tool_hang/ph/windows_K3_c2.5_g5_h36.hdf5 \
        --out data/robomimic/datasets/tool_hang/ph/windows_K3_c2.5_g5_joint.hdf5
Each fit in fits/ gets a 1D cubic Bézier channel on its knot times (tanh-ramp target, G_0 = g_0 where the pose fit fixed
H_0 = q_0). The last handle of each window is rescaled for rho = 1 at the window end, as cut_windows does for H_K.
The windows are unchanged; new datasets: windows/grip_g (W, K + 1), windows/grip_G (W, K + 1),
windows/grip_v0 (W,), and fits/<stem>/grip_controls (2 (K_fit + 1),).
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from bezier_rfm.fitting.gripper import window_end_handle
from fit_gripper import CONTROL_DT, design, ramp


def fit_controls(h, t, target, fix_g0):
    """Fit the gripper controls by linear least squares, optionally with G_0 = g_0.

    Args:
        h (np.ndarray): Segment durations in s, shape (K,).
        t (np.ndarray): Target times relative to knot 0, shape (M,).
        target (np.ndarray): Target values, shape (M,).
        fix_g0 (bool): Whether the first handle equals the first knot value.

    Returns:
        tuple: Knot values g, shape (K + 1,), and handles G, shape (K + 1,).
    """
    a = design(h, t)
    k1 = len(h) + 1
    if fix_g0:
        # G_0 = g_0: merge the G_0 column into the g_0 column and solve without it.
        a[:, 0] += a[:, k1]
        a = np.delete(a, k1, axis=1)
    x = np.linalg.lstsq(a, target, rcond=None)[0]
    if fix_g0:
        x = np.insert(x, k1, x[0])
    return x[:k1], x[k1:]


def fit_group(group, sigma):
    """Fit the gripper channel of one fit group of a windows file.

    Args:
        group (h5py.Group): fits/<stem> with h, targets and the t0, targets_n_real and fix_h0 attributes.
        sigma (float): tanh time scale in s.

    Returns:
        tuple: g (K + 1,), G (K + 1,), and the switch mismatch count of the thresholded spline on the real commands.
    """
    h, t0, n_real = group["h"][:], float(group.attrs["t0"]), int(group.attrs["targets_n_real"])
    command = group["targets"][:, 6]
    t = CONTROL_DT * np.arange(len(command)) - t0
    # Row 0 is the start pose, not a command; tail rows are included, as the windows cover them.
    rows = np.flatnonzero((np.arange(len(command)) >= 1) & (t >= 0) & (t <= h.sum() + 1e-9))
    g, big_g = fit_controls(h, t[rows], ramp(command[rows], t[rows], sigma), bool(group.attrs["fix_h0"]))
    real = rows[rows <= n_real]
    value = design(h, t[real]) @ np.r_[g, big_g]
    return g, big_g, int(np.sum(np.where(value > 0, 1.0, -1.0) != command[real]))


def main():
    """Copy the windows file, fit every fit's gripper channel, and slice it per window.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=0.05, help="tanh time scale of the gripper target (s)")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists. Delete it first to write it again")

    temporary = args.out.with_name(args.out.name + ".tmp")
    with h5py.File(args.windows, "r") as src, h5py.File(temporary, "w") as dst:
        for key in src:
            src.copy(key, dst)
        dst.attrs.update(src.attrs)
        w = dst["windows"]
        demo, grid, knot, h_win = w["demo"][:], w["grid"][:], w["knot"][:], w["h"][:]
        k = h_win.shape[1]
        grip_g, grip_big_g = np.full((len(demo), k + 1), np.nan), np.full((len(demo), k + 1), np.nan)
        mismatch, gripper = 0, w["gripper"][:]
        samples = gripper.shape[1] // k
        sample_agree = np.zeros(gripper.shape, bool)
        for stem, group in dst["fits"].items():
            g, big_g, bad = fit_group(group, args.sigma)
            mismatch += bad
            group.create_dataset("grip_controls", data=np.r_[g, big_g])
            name, gi = stem.rsplit("_g", 1)
            sel = np.flatnonzero((demo == int(name.split("_")[1])) & (grid == int(gi)))
            j = knot[sel][:, None] + np.arange(k + 1)
            h_fit = group["h"][:]
            # The window durations must be the fit's durations from the window's start knot.
            assert np.allclose(h_fit[j[:, :-1]], h_win[sel]), stem
            grip_g[sel], grip_big_g[sel] = g[j], big_g[j]
            # As cut_windows for H_K: rho = h_{j+K-1} / h_{j+K}, with the last fit duration repeated after the fit.
            h_after = np.r_[h_fit, h_fit[-1]][j[:, -1]]
            grip_big_g[sel, k] = window_end_handle(g[j[:, -1]], big_g[j[:, -1]], h_fit[j[:, -2]], h_after)
            # Thresholded channel at the window's gripper sample times (u = i / samples in each segment) vs the stored
            # latest-command samples; they can differ only inside the 50 ms step of a switch.
            tau = np.r_[0.0, np.cumsum(h_fit)]
            u = np.arange(samples) / samples
            t_s = (tau[j[:, :-1], None] + u * h_fit[j[:, :-1], None]).reshape(len(sel), -1)
            value = (design(h_fit, t_s.ravel()) @ np.r_[g, big_g]).reshape(t_s.shape)
            sample_agree[sel] = np.where(value > 0, 1.0, -1.0) == gripper[sel]
        assert not np.isnan(grip_g).any(), "some windows have no fit group"
        n_fits = len(dst["fits"])
        w.create_dataset("grip_g", data=grip_g)
        w.create_dataset("grip_G", data=grip_big_g)
        # Start slope of the channel in 1/s, as v0 for the poses: 3 (G_0 - g_0) / h_1.
        w.create_dataset("grip_v0", data=3 * (grip_big_g[:, 0] - grip_g[:, 0]) / h_win[:, 0])
        settings = json.loads(dst.attrs["settings"])
        dst.attrs["settings"] = json.dumps({**settings, "gripper_channel": {"source": str(args.windows), "target": "tanh",
                                                                            "sigma": args.sigma, "fix_g0": "fix_h0"}})
    os.replace(temporary, args.out)
    print(f"Wrote {args.out}: {len(demo)} windows, {n_fits} fits")
    print(f"Thresholded channel vs raw commands (real rows): {mismatch} mismatches")
    print(f"Thresholded channel vs stored window gripper samples: {sample_agree.mean():.5f} agree "
          f"({int((~sample_agree).sum())} of {sample_agree.size} differ)")
    print(f"grip_g range [{grip_g.min():.3f}, {grip_g.max():.3f}], grip_v0 |max| {np.abs(3 * (grip_big_g[:, 0] - grip_g[:, 0]) / h_win[:, 0]).max():.2f} 1/s")


if __name__ == "__main__":
    main()
