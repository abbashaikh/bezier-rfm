"""Title-slide visual: generalized de Casteljau construction of a cubic Bezier curve on S^2 (after Hanik et al. 2020, Fig. 1 left)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sphere_spline import AZIM, ELEV, de_casteljau, geodesic, lift, s2_exp  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "figures" / "title"
U_STAR = 2.0 / 3.0  # parameter of the constructed point
CTRL_XY = [(-0.42, 0.48), (-0.62, -0.42), (0.62, -0.42), (0.42, 0.48)]  # U shape in the camera tangent plane
plt.rcParams["mathtext.fontset"] = "cm"

# Label text and screen offset (right, up; radians) per de Casteljau level, in the notation of the RSS2027 abstract.
LABELS = [
    [(r"$\boldsymbol{b}_0$", (-0.08, 0.04)), (r"$\boldsymbol{b}_1$", (-0.08, -0.05)),
     (r"$\boldsymbol{b}_2$", (0.10, -0.05)), (r"$\boldsymbol{b}_3$", (0.10, 0.04))],
    [(r"$\boldsymbol{b}^{(1)}_0$", (-0.10, 0.0)), (r"$\boldsymbol{b}^{(1)}_1$", (0.0, -0.08)),
     (r"$\boldsymbol{b}^{(1)}_2$", (0.12, 0.0))],
    [(r"$\boldsymbol{b}^{(2)}_0$", (0.0, 0.09)), (r"$\boldsymbol{b}^{(2)}_1$", (0.11, -0.06))],
    [(r"$\beta(\frac{2}{3})$", (-0.11, 0.06))],
]


def camera_frame():
    """Return the camera direction and the screen right and up axes on S^2.

    Returns:
        tuple: Camera direction, right, and up vectors, each shape (3,).
    """
    e, a = np.deg2rad(ELEV), np.deg2rad(AZIM)
    c = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], c)
    right /= np.linalg.norm(right)
    return c, right, np.cross(c, right)


def control_points():
    """Place four control points on S^2 around the camera direction.

    Returns:
        list[np.ndarray]: Control points p0..p3, each shape (3,).
    """
    c, right, up = camera_frame()
    return [s2_exp(c, x * right + y * up) for x, y in CTRL_XY]


def arc(x, y, n=80):
    """Sample the geodesic from x to y.

    Args:
        x (np.ndarray): Start point, shape (3,).
        y (np.ndarray): End point, shape (3,).
        n (int): Number of samples.

    Returns:
        np.ndarray: Points on S^2, shape (n, 3).
    """
    return np.stack([geodesic(x, y, u) for u in np.linspace(0, 1, n)])


def sphere_axes():
    """Create a figure with the shaded sphere and its front lat/long grid.

    Returns:
        tuple: Matplotlib figure and 3D axes.
    """
    fig = plt.figure(figsize=(8, 8), facecolor="white")
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.set_facecolor("white")

    # Shaded sphere (same style as sphere_spline.py).
    th, ph = np.meshgrid(np.linspace(0, np.pi, 160), np.linspace(0, 2 * np.pi, 320))
    X, Y, Z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    ls = LightSource(azdeg=AZIM + 200, altdeg=40)
    base = np.array([0.86, 0.90, 0.96])
    shade = ls.shade_normals(np.stack([X, Y, Z], -1), fraction=1.0)[..., None]
    rgb = np.clip(base * (0.62 + 0.38 * shade), 0, 1)
    ax.plot_surface(X, Y, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=0)

    # Front-side lat/long grid.
    e, a = np.deg2rad(ELEV), np.deg2rad(AZIM)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    def front(pts):
        pts = lift(pts, 1.001).copy()
        pts[pts @ cam < 0.02] = np.nan
        return pts

    t = np.linspace(0, 2 * np.pi, 400)
    for lat in np.deg2rad(np.arange(-60, 61, 30)):
        p = front(np.stack([np.cos(lat) * np.cos(t), np.cos(lat) * np.sin(t), np.full_like(t, np.sin(lat))], -1))
        ax.plot(*p.T, color="#9aa7bb", lw=0.5, alpha=0.6, zorder=1)
    s = np.linspace(-np.pi / 2, np.pi / 2, 200)
    for lon in np.deg2rad(np.arange(0, 180, 30)):
        for sign in (1, -1):
            p = front(np.stack([sign * np.cos(s) * np.cos(lon), sign * np.cos(s) * np.sin(lon), np.sin(s)], -1))
            ax.plot(*p.T, color="#9aa7bb", lw=0.5, alpha=0.6, zorder=1)

    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect((1, 1, 1))
    lim = 0.72
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_zlim(-lim, lim)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def label(ax, p, text, offset, color):
    """Write text next to point p, offset along the screen axes projected onto its tangent plane.

    Args:
        ax (Axes3D): Target axes.
        p (np.ndarray): Point on S^2, shape (3,).
        text (str): Label text.
        offset (tuple[float, float]): Screen offset (right, up), radians.
        color (str): Text color.
    """
    _, right, up = camera_frame()
    v = offset[0] * right + offset[1] * up
    ax.text(*lift(s2_exp(p, v - (v @ p) * p), 1.01), text, color=color, fontsize=20, ha="center", va="center", zorder=8)


def save(fig, name):
    """Save the figure as PNG, PDF, and SVG under OUT_DIR and close it.

    Args:
        fig (Figure): Figure to save.
        name (str): File stem.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def draw(ctrl):
    """Render the construction figure and save PNG, PDF, and SVG.

    Args:
        ctrl (list[np.ndarray]): Control points p0..p3, each shape (3,).
    """
    fig, ax = sphere_axes()
    curve_c, ctrl_c, lvl1_c, lvl2_c, star_c = "#1f3a93", "#5f6b7a", "#2a9d8f", "#1b6f63", "#e07a1f"
    levels = de_casteljau(ctrl, U_STAR)

    # Control polygon (level 0) and construction geodesics (levels 1 and 2).
    for pts, col, lw in ((levels[0], ctrl_c, 1.6), (levels[1], lvl1_c, 1.6), (levels[2], lvl2_c, 1.8)):
        for x, y in zip(pts[:-1], pts[1:]):
            ax.plot(*lift(arc(x, y), 1.002).T, color=col, lw=lw, zorder=2)

    # Bezier curve.
    curve = np.stack([de_casteljau(ctrl, u)[-1][0] for u in np.linspace(0, 1, 200)])
    ax.plot(*lift(curve).T, color=curve_c, lw=3.0, solid_capstyle="round", zorder=3)

    # Construction points, control points, and the constructed point.
    ax.scatter(*lift(np.stack(levels[1])).T, s=30, color=lvl1_c, edgecolor="white", linewidth=1.0, depthshade=False, zorder=4)
    ax.scatter(*lift(np.stack(levels[2])).T, s=30, color=lvl2_c, edgecolor="white", linewidth=1.0, depthshade=False, zorder=4)
    ax.scatter(*lift(np.stack(ctrl[1:3])).T, s=46, facecolor="white", edgecolor=ctrl_c, linewidth=1.6, depthshade=False, zorder=5)
    ax.scatter(*lift(np.stack([ctrl[0], ctrl[3]])).T, s=70, color="#0b1a4a", edgecolor="white", linewidth=1.2, depthshade=False, zorder=6)
    ax.scatter(*lift(levels[3][0]).T, s=90, color=star_c, edgecolor="white", linewidth=1.4, depthshade=False, zorder=7)

    for pts, labels, col in zip(levels, LABELS, ("#0b1a4a", lvl1_c, lvl2_c, star_c)):
        for p, (text, offset) in zip(pts, labels):
            label(ax, p, text, offset, col)
    save(fig, "sphere_de_casteljau")


if __name__ == "__main__":
    draw(control_points())
