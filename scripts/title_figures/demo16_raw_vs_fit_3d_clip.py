"""Clip: raw commands vs least-squares S-fit (c=2.5) of one Tool Hang demo as overlaid 3D paths with frames at the fit knots, over a knot timeline."""

import json
from pathlib import Path

import cv2
import h5py
import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from bezier_rfm.datasets.robomimic import require
from bezier_rfm.fitting.knots import CONTROL_DT

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
DEMO, T1 = "demo_16", 4.0
RAW_FILE, FIT_FILE = ROOT / "low_dim_abs.hdf5", ROOT / "bezier_h34_rest_c2.5_S.hdf5"
OUT = Path("figures/clips/demo16_raw_vs_S_3d_0-4s.mp4")
SIZE, STRIP_H, FRAME_LEN = 720, 170, 0.02  # 3D panel (px), timeline height (px), frame axis length (m)
ELEV, AZIM = 20.0, -25.0  # frontview camera looks along -x; turned 25 deg so depth (x) is visible
RAW_C, FIT_C, RAW_PATH_C = "#8c8c8c", "#1f3a93", "#b5b5b5"
FIT_AXES_C = ("tab:red", "tab:green", "tab:blue")


def knot_poses(actions, tau):
    """Interpolate positions and orientations of a 20 Hz action path at the given times.

    Args:
        actions (np.ndarray): Actions, shape (N, 7).
        tau (np.ndarray): Query times, s, shape (k,).

    Returns:
        tuple: Positions (k, 3) and Rotation of length k.
    """
    step_t = CONTROL_DT * np.arange(len(actions))
    pos = np.stack([np.interp(tau, step_t, actions[:, j]) for j in range(3)], -1)
    return pos, Slerp(step_t, Rotation.from_rotvec(actions[:, 3:6]))(tau)


def timeline(tau, width):
    """Draw the knot timeline from 0 to T1: raw command ticks and S-fit knot markers.

    Args:
        tau (np.ndarray): S-fit knot times in [0, T1], s.
        width (int): Image width, px.

    Returns:
        tuple: RGB image (STRIP_H, width, 3), a function from time (s) to x pixel, and the axes' pixel rows (top, bottom).
    """
    fig = plt.figure(figsize=(width / 100, STRIP_H / 100), dpi=100)
    ax = fig.add_axes([0.05, 0.32, 0.92, 0.36])
    rows = (int(STRIP_H * (1 - 0.68)), int(STRIP_H * (1 - 0.32)))
    t_raw = CONTROL_DT * np.arange(int(round(T1 / CONTROL_DT)) + 1)
    ax.vlines(t_raw, 0.0, 0.35, color=RAW_C, lw=0.8, label="Raw commands")
    ax.plot(tau, np.full_like(tau, 0.6), "o", color=FIT_C, ms=6, label="Speed-adaptive fit knots")
    ax.vlines(tau, 0.0, 0.6, color=FIT_C, lw=1.0, alpha=0.5)
    ax.set(xlim=(0, T1), ylim=(0, 1), yticks=[])
    ax.set_xlabel("t (s)")
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9, ncol=2, frameon=False)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(0, 0), (T1, 0)])[:, 0]
    plt.close(fig)
    return image, lambda time: int(round(x0 + (x1 - x0) * time / T1)), rows


class OverlayPlot:
    """Matplotlib 3D view of the raw and fitted paths, redrawn to SIZE x SIZE images."""

    def __init__(self, raw, fit, raw_knots):
        """Set up the figure with the full raw path and frames, and a legend.

        Args:
            raw (np.ndarray): Raw commanded positions up to T1, shape (n, 3).
            fit (np.ndarray): Fitted commanded positions up to T1, shape (n, 3).
            raw_knots (tuple): Raw positions (k, 3) and Rotation at the knot times.
        """
        self.fit = fit
        self.fig = plt.figure(figsize=(SIZE / 100, SIZE / 100), dpi=100, facecolor="white")
        ax = self.fig.add_axes([0.0, 0.0, 1.0, 0.94], projection="3d", computed_zorder=False)
        self.raw_trace, = ax.plot(*raw.T, color=RAW_PATH_C, lw=3.0, zorder=1, label="Raw commands")
        self.fit_trace, = ax.plot([], [], [], color=FIT_C, lw=1.8, zorder=2, label="Speed-adaptive fit")
        both = np.concatenate([raw, fit])
        lo, hi = both.min(0) - FRAME_LEN, both.max(0) + FRAME_LEN
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]), xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        ax.set_box_aspect(hi - lo)
        ax.view_init(elev=ELEV, azim=AZIM)
        ax.tick_params(labelsize=8)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            axis.label.set_size(9)
            axis.pane.set_facecolor((0.97, 0.97, 0.98, 1.0))
        self.fig.legend(handles=[self.raw_trace, self.fit_trace], loc="upper center", ncol=2, fontsize=10, frameon=False)
        self.ax, self.n_frames = ax, 0
        # The raw path and its frames are static; only the fit animates.
        for p, rot in zip(*raw_knots):
            self._draw_frame(p, rot, (RAW_C,) * 3, 2.4, 3)

    def _draw_frame(self, p, rot, colors, lw, zorder):
        """Draw a small axis triad at p with orientation rot."""
        return [self.ax.plot(*np.stack([p, p + FRAME_LEN * axis]).T, color=col, lw=lw, zorder=zorder)[0]
                for axis, col in zip(rot.as_matrix().T, colors)]

    def render(self, step, tip_pose, knots, n_knots):
        """Draw the fit up to a step with frames at the first n_knots knots and at the tip.

        Args:
            step (int): Current action step.
            tip_pose (tuple): Fit position (3,) and Rotation at the step.
            knots (tuple): Fit positions (k, 3) and Rotation at the knot times.
            n_knots (int): Number of knots reached so far.

        Returns:
            np.ndarray: RGB image, shape (SIZE, SIZE, 3).
        """
        self.fit_trace.set_data_3d(*self.fit[: step + 1].T)
        while self.n_frames < n_knots:
            self._draw_frame(knots[0][self.n_frames], knots[1][self.n_frames], FIT_AXES_C, 1.2, 4)
            self.n_frames += 1
        tip = self._draw_frame(*tip_pose, FIT_AXES_C, 2.0, 6)
        self.fig.canvas.draw()
        image = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        for line in tip:
            line.remove()
        return image


def main():
    """Write the overlaid raw vs S-fit clip from 0 to T1."""
    n_steps = int(round(T1 / CONTROL_DT))
    with h5py.File(RAW_FILE, "r") as fr, h5py.File(FIT_FILE, "r") as fs:
        raw = fr[f"data/{DEMO}/actions"][:]
        fit = fs[f"data/{DEMO}/actions"][:]
        h = fs[f"data/{DEMO}/bezier"].attrs["h"]
        require(json.loads(fs["data"].attrs["bezier"])["c"] == 2.5, "fit file is not c = 2.5")

    tau = np.concatenate([[0.0], np.cumsum(h)])
    tau = tau[tau <= T1 + 1e-9]
    # Frames sit on the plotted 20 Hz paths at the fit knot times (stored knots fall between control steps).
    fit_knots = knot_poses(fit, tau)
    fit_rot = Rotation.from_rotvec(fit[:, 3:6])
    err = np.linalg.norm(raw[: n_steps + 1, :3] - fit[: n_steps + 1, :3], axis=1)
    print(f"{DEMO}: {len(tau)} knots in 0-{T1:.0f} s, position error mean {1e3 * err.mean():.1f} mm, max {1e3 * err.max():.1f} mm")

    plot = OverlayPlot(raw[: n_steps + 1, :3], fit[: n_steps + 1, :3], knot_poses(raw, tau))
    strip, to_x, (top, bottom) = timeline(tau, SIZE)
    frames = []
    for i in range(n_steps + 1):
        time = i * CONTROL_DT
        panel = plot.render(i, (fit[i, :3], fit_rot[i]), fit_knots, int(np.sum(tau <= time + 1e-9)))
        bar = strip.copy()
        cv2.line(bar, (to_x(time), top), (to_x(time), bottom), (0, 0, 0), 2)
        cv2.putText(bar, f"t = {time:5.2f} s", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        frames.append(np.concatenate([panel, bar], axis=0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(OUT, frames, fps=20, macro_block_size=1)
    imageio.imwrite(OUT.with_suffix(".png"), frames[-1])
    print(f"Wrote {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
