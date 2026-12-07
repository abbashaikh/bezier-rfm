"""Pack one grid (default g0) of fit_knots.py --grids outputs into a single combined HDF5 for screen_replay.py."""

import argparse
import json
import os
from pathlib import Path

import h5py


def main():
    """Pack per-demo grid fit files into one combined HDF5 file.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits-dir", type=Path, required=True, help="Directory containing <demo>_g<i>.hdf5 files")
    parser.add_argument("--out", type=Path, required=True, help="Output combined HDF5 path")
    parser.add_argument("--raw", type=Path, default=root / "low_dim_abs.hdf5", help="Raw dataset supplying demo list and env_args")
    parser.add_argument("--grid", type=int, default=0, help="Grid index to pack (default: 0)")
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"{args.out} exists. Delete it first to write it again")

    with h5py.File(args.raw, "r") as raw:
        env_args = raw["data"].attrs["env_args"]
        demos = sorted(raw["data"].keys(), key=lambda k: int(k.split("_")[1]))

    missing = [name for name in demos if not (args.fits_dir / f"{name}_g{args.grid}.hdf5").exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} fit files (first: {missing[0]}_g{args.grid}.hdf5)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    with h5py.File(tmp, "w") as dst:
        data = dst.create_group("data")
        data.attrs["env_args"] = env_args
        for i, name in enumerate(demos):
            with h5py.File(args.fits_dir / f"{name}_g{args.grid}.hdf5", "r") as src:
                if i == 0:
                    meta = {k: src.attrs[k].item() if hasattr(src.attrs[k], "item") else src.attrs[k]
                            for k in ("c", "h_min", "reg_weight", "offset", "rest_start") if k in src.attrs}
                    data.attrs["bezier"] = json.dumps(meta)
                group = data.create_group(name)
                group.create_dataset("actions", data=src["actions"][:])
                bezier = group.create_group("bezier")
                for key in ("q_pos", "q_rot", "H_pos", "H_rot"):
                    bezier.create_dataset(key, data=src[key][:])
                bezier.attrs["h"] = src["h"][:]
                if "diagnostics" in src.attrs:
                    bezier.attrs["diagnostics"] = src.attrs["diagnostics"]
    os.replace(tmp, args.out)
    print(f"Packed {len(demos)} demos (grid {args.grid}) into {args.out}")


if __name__ == "__main__":
    main()
