"""Title-slide visual: uniform clock vs. speed-adaptive segment clock on one fast-slow-fast path."""

from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.colors import to_rgb

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

OUT_DIR = Path(__file__).resolve().parents[2] / "figures" / "title"

N_SEG = 16  # segments per panel; both panels get N_SEG + 1 knots
V_FAST, V_SLOW = 1.0, 0.25  # path speed on the sweeps and in the curl
V0, H_MIN = 0.05, 0.2  # segment-clock rest offset and minimum duration
SWEEP_X, SWEEP_Y, CURL_R = 2.0, 0.18, 0.25
FPS, HOLD_S, PULSE_S = 30, 1.2, 0.45

CURVE_C, KNOT_C, POINT_C, FAINT_C, BAND_C, AXIS_C = "#1f3a93", "#0b1a4a", "#e07a1f", "#c9d3e3", "#eef2f8", "#8a94a6"


def build_path(n=6000):
    """Sample the left-to-right path and its timing in physical time.

    Args:
        n (int): Samples per piece.

    Returns:
        tuple: Times (m,), positions (m, 2), speeds (m,), and (start, end) times of the curl.
    """
    # Left sweep ends at the origin heading +x, one counterclockwise curl above it, right sweep.
    x1 = np.linspace(-SWEEP_X, 0, n)
    left = np.stack([x1, -SWEEP_Y * (1 - np.cos(np.pi * x1 / SWEEP_X))], -1)
    ph = np.linspace(-np.pi / 2, 1.5 * np.pi, n)
    curl = np.stack([CURL_R * np.cos(ph), CURL_R + CURL_R * np.sin(ph)], -1)
    x2 = np.linspace(0, SWEEP_X, n)
    right = np.stack([x2, SWEEP_Y * (1 - np.cos(np.pi * x2 / SWEEP_X))], -1)
    xy = np.concatenate([left, curl[1:], right[1:]])

    ell = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    l1, l2 = ell[n - 1], ell[2 * n - 2]  # arc length at curl start and end
    margin, width = 0.08, 0.06
    w = 0.5 * (np.tanh((ell - l1 + margin) / width) - np.tanh((ell - l2 - margin) / width))
    speed = V_FAST * (1 - w) + V_SLOW * w

    dt = np.diff(ell) / (0.5 * (speed[1:] + speed[:-1]))
    t = np.concatenate([[0.0], np.cumsum(dt)])
    return t, xy, speed, (t[n - 1], t[2 * n - 2])


def segment_clock(t, speed):
    """Integrate the speed-driven segment clock, scaled so that s(T) = N_SEG.

    Args:
        t (np.ndarray): Times, shape (m,).
        speed (np.ndarray): Path speed at each time, shape (m,).

    Returns:
        np.ndarray: Clock value s(t), shape (m,).
    """

    def clock(c):
        rate = np.minimum(1.0 / (c * (speed + V0)), 1.0 / H_MIN)
        return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])

    # Bisect c; s(T) decreases with c.
    lo, hi = 1e-3, 1e3
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if clock(mid)[-1] > N_SEG else (lo, mid)
    return clock(np.sqrt(lo * hi))


def check(knot_sets, T):
    """Print and assert knot counts and minimum segment duration.

    Args:
        knot_sets (list[np.ndarray]): Knot times per panel, each shape (N_SEG + 1,).
        T (float): Path duration.
    """
    print(f"T = {T:.2f} s")
    for name, tk in zip(("uniform", "segment"), knot_sets):
        h = np.diff(tk)
        print(f"{name}: {len(tk)} knots, h =", np.round(h, 2))
        assert len(tk) == N_SEG + 1 and abs(tk[-1] - T) < 1e-6
    assert np.diff(knot_sets[1]).min() >= H_MIN - 1e-6


def setup_axes(fig, T, d_max):
    """Create path and knot-density axes for both panels.

    Args:
        fig (plt.Figure): Target figure.
        T (float): Path duration.
        d_max (float): Largest knot density over both panels.

    Returns:
        list[tuple[plt.Axes, plt.Axes]]: (path, density) axes for the uniform and segment panels.
    """
    pairs = []
    for top in (0.98, 0.49):
        ax_p = fig.add_axes([0.02, top - 0.24, 0.96, 0.24])
        ax_p.set_aspect("equal")
        ax_p.set_xlim(-2.1, 2.1)
        ax_p.set_ylim(-0.45, 0.6)
        ax_p.set_axis_off()

        ax_c = fig.add_axes([0.07, top - 0.43, 0.86, 0.16])
        ax_c.set_xlim(0, T * 1.02)
        ax_c.set_ylim(0, d_max * 1.15)
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        for side in ("top", "right"):
            ax_c.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax_c.spines[side].set_color(AXIS_C)
            ax_c.spines[side].set_linewidth(1.0)
        pairs.append((ax_p, ax_c))
    return pairs


def density_xy(tk, upto):
    """Return the knot density 1/h_k as a post-step curve up to a given time.

    Args:
        tk (np.ndarray): Knot times, shape (N_SEG + 1,).
        upto (float): End time of the curve.

    Returns:
        tuple[np.ndarray, np.ndarray]: Step x and y, shape (j,) each.
    """
    rate = 1.0 / np.diff(tk)
    j = max(int(np.searchsorted(tk, upto, side="right")), 1)
    j = min(j, N_SEG)
    return np.append(tk[:j], upto), np.append(rate[:j], rate[j - 1])


def draw_static(ax_p, ax_c, xy, tk, band):
    """Draw the background layers shared by the PNG and the animation.

    Args:
        ax_p (plt.Axes): Path axes.
        ax_c (plt.Axes): Density axes.
        xy (np.ndarray): Path samples, shape (m, 2).
        tk (np.ndarray): Knot times, shape (N_SEG + 1,).
        band (tuple[float, float]): Curl start and end times.
    """
    ax_p.plot(*xy.T, color=FAINT_C, lw=2.2, solid_capstyle="round", zorder=0)
    ax_c.axvspan(*band, color=BAND_C, lw=0, zorder=0)
    ax_c.plot(*density_xy(tk, tk[-1]), drawstyle="steps-post", color=FAINT_C, lw=2.0, zorder=1)


def render_png(xy, knot_sets, pos_at, band, d_max):
    """Save the static frame with full paths, densities, and all knots.

    Args:
        xy (np.ndarray): Path samples, shape (m, 2).
        knot_sets (list[np.ndarray]): Knot times per panel.
        pos_at (callable): Map times (k,) to positions (k, 2).
        band (tuple[float, float]): Curl start and end times.
        d_max (float): Largest knot density over both panels.
    """
    fig = plt.figure(figsize=(8, 8), facecolor="white")
    for (ax_p, ax_c), tk in zip(setup_axes(fig, knot_sets[0][-1], d_max), knot_sets):
        kp = pos_at(tk)
        draw_static(ax_p, ax_c, xy, tk, band)
        ax_p.plot(*xy.T, color=CURVE_C, lw=3.0, solid_capstyle="round", zorder=1)
        ax_p.scatter(*kp.T, s=50, color=KNOT_C, edgecolor="white", linewidth=1.2, zorder=3)
        ax_c.plot(*density_xy(tk, tk[-1]), drawstyle="steps-post", color=CURVE_C, lw=2.2, zorder=2)
        ax_c.scatter(tk, np.zeros_like(tk), marker="|", s=120, linewidth=1.8, color=KNOT_C, zorder=3, clip_on=False)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"segment_clock.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def render_mp4(xy, t, knot_sets, pos_at, band, d_max):
    """Save the animation of both clocks, holding the last frame before it restarts.

    Args:
        xy (np.ndarray): Path samples, shape (m, 2).
        t (np.ndarray): Times, shape (m,).
        knot_sets (list[np.ndarray]): Knot times per panel.
        pos_at (callable): Map times (k,) to positions (k, 2).
        band (tuple[float, float]): Curl start and end times.
        d_max (float): Largest knot density over both panels.
    """
    T = t[-1]
    fig = plt.figure(figsize=(8, 8), facecolor="white")
    panels = []
    for (ax_p, ax_c), tk in zip(setup_axes(fig, T, d_max), knot_sets):
        kp = pos_at(tk)
        draw_static(ax_p, ax_c, xy, tk, band)
        trail, = ax_p.plot([], [], color=CURVE_C, lw=3.0, solid_capstyle="round", zorder=1)
        knots = ax_p.scatter(*kp.T, s=50, color=KNOT_C, edgecolor="white", linewidth=1.2, zorder=3)
        ring = ax_p.scatter([0], [0], s=0, facecolor="none", edgecolor=POINT_C, linewidth=2.0, zorder=4)
        point = ax_p.scatter([0], [0], s=110, color=POINT_C, edgecolor="white", linewidth=1.5, zorder=5)
        dens, = ax_c.plot([], [], drawstyle="steps-post", color=CURVE_C, lw=2.2, zorder=2)
        ticks = ax_c.scatter(tk, np.zeros_like(tk), marker="|", s=120, linewidth=1.8, color=KNOT_C, zorder=3, clip_on=False)
        cursor = ax_c.axvline(0, color=POINT_C, lw=1.8, zorder=4)
        panels.append((tk, kp, trail, knots, ring, point, dens, ticks, cursor))

    n_run, n_hold = int(round(T * FPS)), int(round(HOLD_S * FPS))
    knot_rgb = to_rgb(KNOT_C)

    def update(i):
        tn = min(i / FPS, T)
        m = np.searchsorted(t, tn, side="right")
        out = []
        for tk, kp, trail, knots, ring, point, dens, ticks, cursor in panels:
            p = pos_at(np.array([tn]))[0]
            trail.set_data(np.append(xy[:m, 0], p[0]), np.append(xy[:m, 1], p[1]))
            point.set_offsets(p[None])

            shown = (tk <= tn + 1e-9).astype(float)
            knots.set_facecolor([(*knot_rgb, a) for a in shown])
            knots.set_edgecolor([(1, 1, 1, a) for a in shown])
            ticks.set_color([(*knot_rgb, a) for a in shown])

            age = tn - tk[shown > 0]
            j = np.argmin(age)
            if age[j] < PULSE_S and tn < T:
                f = age[j] / PULSE_S
                ring.set_offsets(kp[j][None])
                ring.set_sizes([110 + 900 * f])
                ring.set_alpha(1 - f)
            else:
                ring.set_sizes([0])

            dens.set_data(*density_xy(tk, tn))
            cursor.set_xdata([tn, tn])
            out += [trail, knots, ring, point, dens, ticks, cursor]
        return out

    anim = FuncAnimation(fig, update, frames=n_run + 1 + n_hold, blit=False)
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=-1, extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    anim.save(OUT_DIR / "segment_clock.mp4", writer=writer, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t, xy, speed, band = build_path()
    T = t[-1]
    s_uni = N_SEG * t / T
    s_seg = segment_clock(t, speed)
    ticks = np.arange(N_SEG + 1)
    knot_sets = [np.interp(ticks, s_uni, t), np.interp(ticks, s_seg, t)]
    check(knot_sets, T)

    def pos_at(tq):
        return np.stack([np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])], -1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d_max = max((1.0 / np.diff(tk)).max() for tk in knot_sets)
    render_png(xy, knot_sets, pos_at, band, d_max)
    render_mp4(xy, t, knot_sets, pos_at, band, d_max)
