"""Fit 1D cubic Bézier gripper controls (tanh-ramp target) onto fit_knots.py --grids HDF5 files in place."""

import argparse
import re
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_gripper_channel import fit_controls
from fit_gripper import CONTROL_DT, compare, design, ramp


def fit_file(path, sigma):
    """Fit and store grip_g and grip_G in one grid fit HDF5 file.

    Args:
        path (Path): Path to one <demo>_g<i>.hdf5 fit file.
        sigma (float): Tanh ramp time scale in s.

    Returns:
        dict: Per-file agreement and switch statistics on the real demo commands.
    """
    with h5py.File(path, "r+") as f:
        h = f["h"][:]
        t0 = float(f.attrs["t0"])
        n_real = int(f.attrs["n_real"])
        fix_h0 = bool(f.attrs["fix_h0"])
        command = f["targets"][:, 6]
        t = CONTROL_DT * np.arange(len(command)) - t0
        # Row 0 is the start pose, not a command; include brake-and-hold tail rows for full window coverage.
        rows = np.flatnonzero((np.arange(len(command)) >= 1) & (t >= 0.0) & (t <= h.sum() + 1e-9))
        g, big_g = fit_controls(h, t[rows], ramp(command[rows], t[rows], sigma), fix_h0)
        for key, val in (("grip_g", g), ("grip_G", big_g)):
            if key in f:
                del f[key]
            f.create_dataset(key, data=val)
        f.attrs["grip_sigma"] = float(sigma)
        f.attrs["grip_target"] = "tanh"

        real = rows[rows <= n_real]
        val = design(h, t[real]) @ np.r_[g, big_g]
        thresh = np.where(val > 0.0, 1.0, -1.0)
        _, errs, extra = compare(command[real], thresh)
        return {
            "n_real": int(len(real)),
            "mismatch": int(np.sum(thresh != command[real])),
            "n_switches": int(len(errs)),
            "missed": int(np.sum(np.isnan(errs))),
            "extra": int(extra),
            "max_abs_err": float(np.nanmax(np.abs(errs))) if np.any(~np.isnan(errs)) else 0.0,
            "g_min": float(g.min()),
            "g_max": float(g.max()),
            "G_min": float(big_g.min()),
            "G_max": float(big_g.max()),
        }


def main():
    """Fit the 1D gripper spline onto every <demo>_g<i>.hdf5 file in --fits-dir.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", type=Path, required=True, help="Directory of <demo>_g<i>.hdf5 files")
    parser.add_argument("--sigma", type=float, default=0.05, help="Tanh ramp time scale in s (default: 0.05)")
    args = parser.parse_args()

    files = sorted(args.fits_dir.glob("demo_*_g*.hdf5"), key=lambda p: tuple(map(int, re.findall(r"\d+", p.stem))))
    if not files:
        raise FileNotFoundError(f"No demo_*_g*.hdf5 files found in {args.fits_dir}")

    stats = [fit_file(p, args.sigma) for p in files]
    total_real = sum(s["n_real"] for s in stats)
    total_mis = sum(s["mismatch"] for s in stats)
    total_sw = sum(s["n_switches"] for s in stats)
    total_missed = sum(s["missed"] for s in stats)
    total_extra = sum(s["extra"] for s in stats)
    max_err = max(s["max_abs_err"] for s in stats)
    print(f"Fitted gripper spline (tanh, sigma={args.sigma} s) on {len(files)} files in {args.fits_dir}")
    print(f"Real command sign agreement: {100 * (1 - total_mis / total_real):.3f}% ({total_mis} / {total_real} mismatches)")
    print(f"Switches: {total_sw} total, {total_missed} missed, {total_extra} extra (chatter), max timing err {max_err:.0f} steps")
    print(f"Control ranges: grip_g [{min(s['g_min'] for s in stats):.3f}, {max(s['g_max'] for s in stats):.3f}], "
          f"grip_G [{min(s['G_min'] for s in stats):.3f}, {max(s['G_max'] for s in stats):.3f}]")


if __name__ == "__main__":
    main()
