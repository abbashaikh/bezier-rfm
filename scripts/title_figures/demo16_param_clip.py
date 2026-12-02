"""Clip: raw vs S-fit (c=2.5) replay of one Tool Hang demo, with a knots-per-second strip as in the H26 videos."""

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
DEMO, T0, T1 = "demo_16", 16.4, 20.0
RAW_FILE, FIT_FILE, SOURCE = ROOT / "low_dim_abs.hdf5", ROOT / "bezier_h34_rest_c2.5_S.hdf5", ROOT / "low_dim_v15.hdf5"
OUT = Path("figures/clips/demo16_raw_vs_S_16.4-20s.mp4")
STRIP_H = 260
STRIP_T = (15.0, 20.0)  # time range shown on the strip


def density_strip(d_raw, d_s, labels, width):
    """Draw raw and S-fit knots per second over STRIP_T.

    Args:
        d_raw (np.ndarray): Raw commands per second at each step, shape (N,).
        d_s (np.ndarray): S-fit segments per second at each step, shape (N,).
        labels (tuple[str, str]): Legend labels for raw and S-fit.
        width (int): Image width, px.

    Returns:
        tuple: RGB image (STRIP_H, width, 3) and a function from time (s) to x pixel.
    """
    t = CONTROL_DT * np.arange(len(d_s))
    t_lo, t_hi = STRIP_T
    fig = plt.figure(figsize=(width / 100, STRIP_H / 100), dpi=100)
    ax = fig.add_axes([0.07, 0.22, 0.91, 0.62])
    ax.step(t, d_raw, where="post", color="tab:gray", lw=1.5, label=labels[0])
    ax.step(t, d_s, where="post", color="tab:blue", lw=1.5, label=labels[1])
    ax.set(xlim=(t_lo, t_hi), ylim=(0, 1.15 * max(d_raw.max(), d_s.max())), ylabel="knots / s")
    ax.set_xlabel("t (s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.27), fontsize=9, ncol=2, frameon=False)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(t_lo, 0), (t_hi, 0)])[:, 0]
    plt.close(fig)
    return image, lambda time: int(round(x0 + (x1 - x0) * (time - t_lo) / (t_hi - t_lo)))


def main():
    """Replay raw and S-fit actions up to T1 and write the clip from T0 to T1."""
    n_steps = int(round(T1 / CONTROL_DT))
    with h5py.File(RAW_FILE, "r") as fr, h5py.File(FIT_FILE, "r") as fs, h5py.File(SOURCE, "r") as src:
        raw = fr[f"data/{DEMO}/actions"][:]
        fit = fs[f"data/{DEMO}/actions"][:]
        h = fs[f"data/{DEMO}/bezier"].attrs["h"]
        c = json.loads(fs["data"].attrs["bezier"])["c"]
        require(c == 2.5, "fit file is not c = 2.5")
        demo = src[f"data/{DEMO}"]
        env = make_env(json.loads(fr["data"].attrs["env_args"]), demo["obs"].keys())
        require(arm_controller(env).input_type == "absolute", "environment is not absolute")
        # Only the first n_steps actions are needed for frames up to T1.
        panels = [replay_images(env, demo, a[:n_steps])[0] for a in (raw, fit)]

    titles = ("Raw commands", "Speed-adaptive fit")
    labels = ("Raw commands", "Speed-adaptive fit")
    d_raw = np.full(len(raw), 1.0 / CONTROL_DT)
    d_s = step_density(h, len(raw))
    strip, to_x = density_strip(d_raw, d_s, labels, 2 * SIZE)
    print(f"{DEMO}: raw {len(raw)} knots ({1 / CONTROL_DT:.0f}/s), S fit K = {len(h)}, "
          f"S knots/s in clip {d_s[int(T0 / CONTROL_DT):n_steps].min():.2f}-{d_s[int(T0 / CONTROL_DT):n_steps].max():.2f}")

    frames = []
    # Frame i shows the state after i actions, so its time is i * CONTROL_DT.
    for i in range(int(round(T0 / CONTROL_DT)), n_steps + 1):
        time = i * CONTROL_DT
        row = []
        for images, title in zip(panels, titles):
            image = images[i].copy()
            cv2.putText(image, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            row.append(image)
        bar = strip.copy()
        cv2.line(bar, (to_x(time), 0), (to_x(time), STRIP_H - 1), (0, 0, 0), 2)
        cv2.putText(bar, f"t = {time:6.2f} s", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        frames.append(np.concatenate([np.concatenate(row, axis=1), bar], axis=0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(OUT, frames, fps=20, macro_block_size=1)
    imageio.imwrite(OUT.with_suffix(".png"), frames[-1])
    print(f"Wrote {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
