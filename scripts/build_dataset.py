"""Build the training windows from the per-grid clock fits of fit_knots.py --grids, and write one hdf5 file.
Fits without a tail get the H27 braking tail here; fits made with --brake-tail (H36) already end with one."""

import argparse
import json
import os
import re
import time
from pathlib import Path

import h5py
import numpy as np

from bezier_rfm.datasets.windows import (OBS_KEYS, cut_windows, end_travel, extend_fit, real_knots, rot_exp, start_mask,
                                        tail_travel, window_targets)

WINDOW_KEYS = ("q_pos", "q_rot", "H_pos", "H_rot", "h", "z", "logits", "v0", "gripper", "obs", "obs_dt", "t_start",
               "demo", "grid", "knot", "n_tail")


def main():
    """Cut the windows of every fit file (adding the H27 braking tail where the fit has none) and write them with the fits.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", type=Path, default=root / "fits_c2.90_g4")
    parser.add_argument("--demos-file", type=Path, default=root / "low_dim_abs_q0start.hdf5",
                        help="Observations, and the raw gripper commands of fits without a tail (use low_dim_abs.hdf5 for --brake-tail fits)")
    parser.add_argument("--out", type=Path, default=root / "windows_K3_c2.90_g4.hdf5")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--a-max", type=float, default=0.8, help="Linear braking cap, m/s^2")
    parser.add_argument("--alpha-max", type=float, default=1.0, help="Angular braking cap, rad/s^2")
    parser.add_argument("--max-pos", type=float, default=0.05, help="Largest tail travel, m")
    parser.add_argument("--max-rot-deg", type=float, default=5.0, help="Largest tail rotation, deg")
    parser.add_argument("--samples-per-seg", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists. Delete it first to write it again")

    files = sorted(args.fits_dir.glob("demo_*_g*.hdf5"), key=lambda p: tuple(map(int, re.findall(r"\d+", p.stem))))
    print(f"Building windows from {len(files)} fits...", flush=True)
    t_all = time.perf_counter()
    tail_args = {"a_max": args.a_max, "alpha_max": args.alpha_max, "max_pos": args.max_pos, "max_rot": np.radians(args.max_rot_deg)}
    parts, fits = [], {}
    with h5py.File(args.demos_file, "r") as demos:
        for i, path in enumerate(files, 1):
            with h5py.File(path, "r") as f:
                fit = {key: f[key][:] for key in ("q_pos", "q_rot", "H_pos", "H_rot", "h")}
                attrs = dict(f.attrs)
                targets = f["targets"][:] if "targets" in f else None
            name = attrs["demo"]
            grid = int(path.stem.split("_g")[-1])
            demo = demos[f"data/{name}"]
            obs = np.concatenate([demo[f"obs/{key}"][:] for key in OBS_KEYS], axis=1)
            if targets is None:
                ext = extend_fit(fit, args.k - 1, h_min=attrs["h_min"], **tail_args)
                w = cut_windows(ext, args.k)
                pos, rot = tail_travel(ext, w)
                start = np.ones(len(pos), bool)
                w.update(window_targets(w, attrs["t0"], demo["actions"][:, 6], obs, args.samples_per_seg))
            else:
                # The tail is part of the fit; the window ends are measured from the last raw command, actions[-1].
                n_real = real_knots(fit, attrs["t0"], attrs["t_end_real"])
                ext = {**fit, "n_real": n_real, "t_b": attrs["t_b"], "h_brake": float("nan"), "full_stop": True}
                w = cut_windows(ext, args.k)
                last = targets[attrs["n_real"]]
                pos, rot = end_travel(w, last[:3], rot_exp(last[3:6]))
                # Gripper samples come from the augmented commands (row i at t = 0.05 i), so the tail holds the last command.
                w.update(window_targets(w, attrs["t0"], targets[:, 6], obs, args.samples_per_seg))
                start = start_mask(w, w["t_start"], attrs["t_end_real"], grid)
            travel = (pos <= args.max_pos) & (rot <= tail_args["max_rot"])
            keep = start & travel
            w["demo"] = np.full(len(keep), int(name.split("_")[1]))
            w["grid"] = np.full(len(keep), grid)
            parts.append({key: w[key][keep] for key in WINDOW_KEYS})
            counts = {"full": int(np.sum(keep & (w["n_tail"] == 0))), "tail_kept": int(np.sum(keep & (w["n_tail"] > 0))),
                      "tail_dropped": int(np.sum(start & ~travel)), "start_dropped": int(np.sum(~start))}
            fits[path.stem] = (ext, attrs, counts, targets)
            print(f"[{i}/{len(files)}] {path.stem}: {counts}, t_b {ext['t_b']:.3f} s, full stop {ext['full_stop']}", flush=True)

    temporary = args.out.with_name(args.out.name + ".tmp")
    with h5py.File(temporary, "w") as g:
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        # Fits with a pre-fit tail are rest-start fits: command i is sent at t = 0.05 (i + 1).
        brake_tail = any(entry[3] is not None for entry in fits.values())
        g.attrs["settings"] = json.dumps({**settings, "obs_keys": OBS_KEYS, "brake_tail": brake_tail, "rest_start": brake_tail})
        windows = g.create_group("windows")
        for key in WINDOW_KEYS:
            windows.create_dataset(key, data=np.concatenate([p[key] for p in parts]))
        for stem, (ext, attrs, counts, targets) in fits.items():
            group = g.create_group(f"fits/{stem}")
            for key in ("q_pos", "q_rot", "H_pos", "H_rot", "h"):
                group.create_dataset(key, data=ext[key])
            if targets is not None:
                group.create_dataset("targets", data=targets)
                group.attrs.update({key: attrs[key] for key in ("t_end_real", "n_brake", "n_hold", "v_end", "fix_h0")})
                # n_real (below) is the knot count of the real segments; the targets row of actions[-1] is kept separately.
                group.attrs["targets_n_real"] = attrs["n_real"]
            group.attrs.update({"demo": attrs["demo"], "offset": attrs["offset"], "c": attrs["c"], "h_min": attrs["h_min"],
                                "t0": attrs["t0"], "n_real": ext["n_real"], "t_b": ext["t_b"], "h_brake": ext["h_brake"],
                                "full_stop": ext["full_stop"], "counts": json.dumps(counts), "fit_diagnostics": attrs["diagnostics"]})
    os.replace(temporary, args.out)
    n = sum(len(p["z"]) for p in parts)
    print(f"Wrote {args.out}: {n} windows from {len(files)} fits ({time.perf_counter() - t_all:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
