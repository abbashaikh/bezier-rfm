"""Clip: 3D commanded S-fit path with knot frames (left), S-fit replay (right), and S-fit knots-per-second strip."""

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
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_side_by_side import SIZE, replay_images  # noqa: E402

from bezier_rfm.datasets.robomimic import arm_controller, make_env, require  # noqa: E402
from bezier_rfm.fitting.knots import CONTROL_DT, step_density  # noqa: E402

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
DEMO, T1 = "demo_16", 16.0
FIT_FILE, SOURCE, ABS_FILE = ROOT / "bezier_h34_rest_c2.5_S.hdf5", ROOT / "low_dim_v15.hdf5", ROOT / "low_dim_abs.hdf5"
OUT = Path("figures/clips/demo16_S_path3d_0-16s.mp4")
STRIP_H, FRAME_LEN = 260, 0.025  # strip height (px), frame axis length (m)
ELEV, AZIM = 20.0, -25.0  # frontview camera looks along -x; turned 25 deg so depth (x) is visible


def density_strip(d_s, width):
    """Draw the S-fit knots per second from 0 to T1.

    Args:
        d_s (np.ndarray): Segments per second at each step, shape (N,).
        width (int): Image width, px.

    Returns:
        tuple: RGB image (STRIP_H, width, 3) and a function from time (s) to x pixel.
    """
    t = CONTROL_DT * np.arange(len(d_s))
    fig = plt.figure(figsize=(width / 100, STRIP_H / 100), dpi=100)
    ax = fig.add_axes([0.07, 0.22, 0.91, 0.62])
    ax.step(t, d_s, where="post", color="tab:blue", lw=1.5, label="Speed-adaptive fit")
    ax.set(xlim=(0, T1), ylim=(0, 1.15 * d_s[: int(T1 / CONTROL_DT) + 1].max()), ylabel="knots / s")
    ax.set_xlabel("t (s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.27), fontsize=9, ncol=1, frameon=False)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(0, 0), (T1, 0)])[:, 0]
    plt.close(fig)
    return image, lambda time: int(round(x0 + (x1 - x0) * time / T1))


class PathPlot:
    """Matplotlib 3D view of the commanded path, redrawn to SIZE x SIZE images."""

    def __init__(self, pos, knot_pos, knot_rot):
        """Set up the figure with the faint full path.

        Args:
            pos (np.ndarray): Commanded positions per step up to T1, shape (n, 3).
            knot_pos (np.ndarray): Knot positions, shape (k, 3).
            knot_rot (Rotation): Knot orientations, length k.
        """
        self.pos, self.knot_pos, self.knot_rot = pos, knot_pos, knot_rot
        self.fig = plt.figure(figsize=(SIZE / 100, SIZE / 100), dpi=100, facecolor="white")
        ax = self.fig.add_axes([0.0, 0.02, 1.0, 0.96], projection="3d", computed_zorder=False)
        ax.plot(*pos.T, color="#c9d3e3", lw=1.5, zorder=0)
        self.trace, = ax.plot([], [], [], color="#1f3a93", lw=2.2, zorder=1)
        lo, hi = pos.min(0) - FRAME_LEN, pos.max(0) + FRAME_LEN
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        ax.set_box_aspect(hi - lo)
        ax.view_init(elev=ELEV, azim=AZIM)
        ax.tick_params(labelsize=7)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.label.set_size(8)
            axis.pane.set_facecolor((0.97, 0.97, 0.98, 1.0))
        self.ax, self.frames = ax, []

    def _draw_frame(self, p, rot, lw, zorder):
        """Draw a small RGB axis triad at p with orientation rot."""
        return [self.ax.plot(*np.stack([p, p + FRAME_LEN * axis]).T, color=col, lw=lw, zorder=zorder)[0]
                for axis, col in zip(rot.as_matrix().T, ("tab:red", "tab:green", "tab:blue"))]

    def render(self, step, rot_now, n_knots):
        """Draw the path up to a step with the first n_knots knot frames and a tip frame.

        Args:
            step (int): Current action step.
            rot_now (Rotation): Commanded orientation at the step.
            n_knots (int): Number of knots reached so far.

        Returns:
            np.ndarray: RGB image, shape (SIZE, SIZE, 3).
        """
        self.trace.set_data_3d(*self.pos[: step + 1].T)
        while len(self.frames) < n_knots:
            k = len(self.frames)
            self.frames.append(self._draw_frame(self.knot_pos[k], self.knot_rot[k], 1.2, 2))
        tip = self._draw_frame(self.pos[step], rot_now, 2.4, 3)
        self.fig.canvas.draw()
        image = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        for line in tip:
            line.remove()
        return image


def main():
    """Replay the S-fit actions up to T1 and write the three-part clip."""
    n_steps = int(round(T1 / CONTROL_DT))
    with h5py.File(FIT_FILE, "r") as fs, h5py.File(SOURCE, "r") as src, h5py.File(ABS_FILE, "r") as fa:
        fit = fs[f"data/{DEMO}/actions"][:]
        h = fs[f"data/{DEMO}/bezier"].attrs["h"]
        require(json.loads(fs["data"].attrs["bezier"])["c"] == 2.5, "fit file is not c = 2.5")
        demo = src[f"data/{DEMO}"]
        env = make_env(json.loads(fa["data"].attrs["env_args"]), demo["obs"].keys())
        require(arm_controller(env).input_type == "absolute", "environment is not absolute")
        # Only the first n_steps actions are needed for frames up to T1.
        sim = replay_images(env, demo, fit[:n_steps])[0]

    # Action i is the command executed during step i; frame i shows the state after i actions.
    step_t = CONTROL_DT * np.arange(len(fit))
    rots = Rotation.from_rotvec(fit[:, 3:6])
    tau = np.concatenate([[0.0], np.cumsum(h)])
    tau = tau[tau <= T1]
    # Place knot frames on the plotted 20 Hz path (stored knots fall between control steps).
    knot_pos = np.stack([np.interp(tau, step_t, fit[:, j]) for j in range(3)], -1)
    knot_rot = Slerp(step_t, rots)(tau)

    plot = PathPlot(fit[: n_steps + 1, :3], knot_pos, knot_rot)
    strip, to_x = density_strip(step_density(h, len(fit)), 2 * SIZE)
    print(f"{DEMO}: {len(tau)} knots in 0-{T1:.0f} s, {n_steps + 1} frames")

    frames = []
    for i in range(n_steps + 1):
        time = i * CONTROL_DT
        a = min(i, len(fit) - 1)
        left = plot.render(a, rots[a], int(np.sum(tau <= time + 1e-9)))
        right = sim[i].copy()
        cv2.putText(left, "Commanded path", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(right, "Speed-adaptive fit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        bar = strip.copy()
        cv2.line(bar, (to_x(time), 0), (to_x(time), STRIP_H - 1), (0, 0, 0), 2)
        cv2.putText(bar, f"t = {time:6.2f} s", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        frames.append(np.concatenate([np.concatenate([left, right], axis=1), bar], axis=0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(OUT, frames, fps=20, macro_block_size=1)
    imageio.imwrite(OUT.with_suffix(".png"), frames[-1])
    print(f"Wrote {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
