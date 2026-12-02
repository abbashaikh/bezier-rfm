"""Clip: raw commands and two fits (S, E with c=2.5, or BSP-9D with eps=0.015) of one Tool Hang demo side by side, with a segments-per-second strip as in the H26 videos."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import h5py
import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_side_by_side import SIZE, replay_images  # noqa: E402

from bezier_rfm.datasets.robomimic import arm_controller, make_env, require  # noqa: E402
from bezier_rfm.fitting.knots import CONTROL_DT, step_density  # noqa: E402

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
HOLD = 60
RAW_FILE, SOURCE = ROOT / "low_dim_abs.hdf5", ROOT / "low_dim_v15.hdf5"
# Panel name and strip color per fit.
PANELS = {"S": ("Speed-adaptive fit", "tab:blue"), "E": ("Error-driven + manifold fit", "tab:red"), "bsp": ("BSP-9D", "tab:orange")}
STRIP_H = 260


def load_fit(key, demo):
    """Read one demo's fitted actions and segment durations.

    Args:
        key (str): Fit key, one of PANELS.
        demo (str): Demo name, e.g. "demo_16".

    Returns:
        tuple: Actions (N, 7) and segment durations (K,), s.
    """
    if key == "bsp":
        with h5py.File(ROOT / "bsp_fits" / "bsp_9d_eps0.015.hdf5", "r") as f:
            settings = json.loads(f["data"].attrs["bsp"])
            require(settings["variant"] == "9d" and settings["max_error"] == 0.015, "BSP file is not 9d, eps = 0.015")
            # BSP knots are a clamped cubic knot vector in control-step units.
            return f[f"data/{demo}/actions"][:], CONTROL_DT * np.diff(np.unique(f[f"data/{demo}/bsp/knots"][:]))
    # E files hold one demo each: the full exp1 E file is on the remote machine, so demos are refit locally.
    path = ROOT / ("bezier_h34_rest_c2.5_S.hdf5" if key == "S" else f"bezier_exp1_rest_c2.5_{demo.replace('_', '')}_E.hdf5")
    with h5py.File(path, "r") as f:
        settings = json.loads(f["data"].attrs["bezier"])
        require(settings["c"] == 2.5 and settings["rule"] == key, f"{path} is not {key}, c = 2.5")
        return f[f"data/{demo}/actions"][:], f[f"data/{demo}/bezier"].attrs["h"]


def density_strip(densities, labels, colors, t_end, width):
    """Draw segments per second for each representation from 0 to t_end.

    Args:
        densities (list[np.ndarray]): Segments per second at each step, each shape (N,).
        labels (list[str]): Legend label per density.
        colors (list[str]): Line color per density.
        t_end (float): Right end of the time axis, s.
        width (int): Image width, px.

    Returns:
        tuple: RGB image (STRIP_H, width, 3), a function from time (s) to x pixel, and the axes' pixel rows (top, bottom).
    """
    fig = plt.figure(figsize=(width / 100, STRIP_H / 100), dpi=100)
    ax = fig.add_axes([0.04, 0.2, 0.94, 0.62])
    for d, label, color in zip(densities, labels, colors):
        ax.step(CONTROL_DT * np.arange(len(d)), d, where="post", color=color, lw=1.5, label=label)
    ax.set(xlim=(0, t_end), ylim=(0, 1.1 * max(d.max() for d in densities)), ylabel="segments / s")
    ax.set_xlabel("t (s)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9, ncol=3, frameon=False)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(0, 0), (t_end, 0)])[:, 0]
    plt.close(fig)
    rows = (int(STRIP_H * (1 - 0.82)), int(STRIP_H * (1 - 0.2)))
    return image, lambda time: int(round(x0 + (x1 - x0) * time / t_end)), rows


def main():
    """Replay raw and two fits of one demo and write the three-panel clip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", default="demo_16")
    parser.add_argument("--fits", nargs=2, choices=sorted(PANELS), default=["S", "bsp"], help="Middle and right panels")
    args = parser.parse_args()
    out = Path(f"figures/clips/{args.demo.replace('_', '')}_raw_{'_'.join(args.fits)}.mp4")
    fits = [load_fit(key, args.demo) for key in args.fits]
    with h5py.File(RAW_FILE, "r") as fr, h5py.File(SOURCE, "r") as src:
        raw = fr[f"data/{args.demo}/actions"][:]
        demo = src[f"data/{args.demo}"]
        env = make_env(json.loads(fr["data"].attrs["env_args"]), demo["obs"].keys())
        require(arm_controller(env).input_type == "absolute", "environment is not absolute")
        runs = [replay_images(env, demo, a, hold=HOLD) for a in [raw] + [actions for actions, _ in fits]]

    n = len(raw)
    duration = n * CONTROL_DT
    densities = [np.full(n, 1.0 / CONTROL_DT)] + [step_density(h, n) for _, h in fits]
    rates = [1.0 / CONTROL_DT] + [len(h) / h.sum() for _, h in fits]
    names = ["Raw commands"] + [PANELS[key][0] for key in args.fits]
    colors = ["tab:gray"] + [PANELS[key][1] for key in args.fits]
    titles = [f"{name} ({rate:.1f} seg/s)" for name, rate in zip(names, rates)]
    for title, (_, success) in zip(titles, runs):
        print(f"{args.demo} {title}: success {success}")

    strip, to_x, (top, bottom) = density_strip(densities, names, colors, duration, 3 * SIZE)
    frames = []
    # Frame i shows the state after i actions; panels that finish early keep their last frame.
    for i in range(max(len(images) for images, _ in runs)):
        time = i * CONTROL_DT
        row = []
        for title, (images, success) in zip(titles, runs):
            image = images[min(i, len(images) - 1)].copy()
            cv2.putText(image, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if i >= len(images) - 1:
                cv2.putText(image, f"success: {success}", (10, SIZE - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            row.append(image)
        bar = strip.copy()
        # The strip ends with the demo; during the hold the cursor stays at its end.
        x = to_x(min(time, duration))
        cv2.line(bar, (x, top), (x, bottom), (0, 0, 0), 2)
        stamp = f"t = {time:6.2f} s" + ("   (hold)" if time > duration else "")
        cv2.putText(bar, stamp, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        frames.append(np.concatenate([np.concatenate(row, axis=1), bar], axis=0))
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, frames, fps=20, macro_block_size=1)
    print(f"Wrote {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
