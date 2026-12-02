"""Title-slide visual: a C1 geodesic cubic Bezier spline on the unit sphere S^2."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

OUT_DIR = Path(__file__).resolve().parents[2] / "figures" / "title"

ELEV, AZIM = 35.0, -60.0
DURATIONS = np.array([1.0, 1.0, 1.0, 1.0, 0.5])


def s2_exp(x, v):
    """Map tangent vector v at x onto S^2.

    Args:
        x (np.ndarray): Base point, shape (3,).
        v (np.ndarray): Tangent vector at x, shape (3,).

    Returns:
        np.ndarray: Point on S^2, shape (3,).
    """
    n = np.linalg.norm(v)
    if n < 1e-12:
        return x.copy()
    return np.cos(n) * x + np.sin(n) * v / n


def s2_log(x, y):
    """Return the initial velocity of the geodesic from x to y.

    Args:
        x (np.ndarray): Base point, shape (3,).
        y (np.ndarray): Target point, shape (3,).

    Returns:
        np.ndarray: Tangent vector at x, shape (3,).
    """
    c = np.clip(x @ y, -1.0, 1.0)
    theta = np.arccos(c)
    if theta < 1e-12:
        return np.zeros(3)
    return theta / np.sin(theta) * (y - c * x)


def geodesic(x, y, u):
    """Evaluate the geodesic from x to y at parameter u.

    Args:
        x (np.ndarray): Start point, shape (3,).
        y (np.ndarray): End point, shape (3,).
        u (float): Parameter in [0, 1].

    Returns:
        np.ndarray: Point on S^2, shape (3,).
    """
    return s2_exp(x, u * s2_log(x, y))


def de_casteljau(ctrl, u):
    """Run generalized de Casteljau on four control points.

    Args:
        ctrl (list[np.ndarray]): Control points b0..b3, each shape (3,).
        u (float): Parameter in [0, 1].

    Returns:
        list[list[np.ndarray]]: Points per level, from the 4 controls to the final point.
    """
    levels = [list(ctrl)]
    while len(levels[-1]) > 1:
        prev = levels[-1]
        levels.append([geodesic(prev[i], prev[i + 1], u) for i in range(len(prev) - 1)])
    return levels


def build_spline():
    """Build segment control points from knots, outgoing handles, and durations.

    Returns:
        list[list[np.ndarray]]: Four control points per segment, each shape (3,).
    """
    # Tangent frame at the camera direction, so the layout is set in screen-like coords.
    e, a = np.deg2rad(ELEV), np.deg2rad(AZIM)
    c = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.cross([0.0, 0.0, 1.0], c)
    right /= np.linalg.norm(right)
    up = np.cross(c, right)

    def onto(p, xy):
        v = xy[0] * right + xy[1] * up
        return v - (v @ p) * p

    # Letter "S" from two touching circles; the first knot is the north pole.
    pole_y = np.pi / 2 - e
    r = 0.33
    knots_xy = [(0.0, pole_y), (-r, pole_y - r), (0.0, pole_y - 2 * r), (r, pole_y - 3 * r), (0.0, pole_y - 4 * r),
                (-r * np.sqrt(0.5), pole_y - 3 * r - r * np.sqrt(0.5))]
    vel_xy = [(-0.55, 0.0), (0.0, -0.55), (0.55, 0.0), (0.0, -0.55), (-0.55, 0.0), (-0.37, 0.37)]
    q = [s2_exp(c, onto(c, k)) for k in knots_xy]
    q[0] = np.array([0.0, 0.0, 1.0])
    vel = [onto(qk, vk) for qk, vk in zip(q, vel_xy)]

    K = len(DURATIONS)
    H = [s2_exp(q[k], DURATIONS[k] * vel[k] / 3) for k in range(K)]
    b_last = s2_exp(q[K], -DURATIONS[K - 1] * vel[K] / 3)

    segments = []
    for k in range(K):
        if k < K - 1:
            rho = DURATIONS[k] / DURATIONS[k + 1]
            b2 = s2_exp(q[k + 1], -rho * s2_log(q[k + 1], H[k + 1]))  # reflected handle
        else:
            b2 = b_last
        segments.append([q[k], H[k], b2, q[k + 1]])
    return segments


def check(segments):
    """Assert unit norm and C1 velocity match in physical time at inner knots.

    Args:
        segments (list[list[np.ndarray]]): Four control points per segment.
    """
    eps = 1e-6
    for k, seg in enumerate(segments):
        for u in np.linspace(0, 1, 50):
            assert abs(np.linalg.norm(de_casteljau(seg, u)[-1][0]) - 1) < 1e-9
        if k + 1 < len(segments):
            nxt = segments[k + 1]
            v_in = (de_casteljau(seg, 1)[-1][0] - de_casteljau(seg, 1 - eps)[-1][0]) / (eps * DURATIONS[k])
            v_out = (de_casteljau(nxt, eps)[-1][0] - de_casteljau(nxt, 0)[-1][0]) / (eps * DURATIONS[k + 1])
            err = np.linalg.norm(v_in - v_out) / np.linalg.norm(v_in)
            print(f"knot {k + 1}: |v-|={np.linalg.norm(v_in):.4f} |v+|={np.linalg.norm(v_out):.4f} rel err={err:.2e}")
            assert err < 1e-4


def lift(p, r=1.004):
    """Scale points slightly off the sphere so they draw above the surface."""
    return np.asarray(p) * r


def draw(segments):
    """Render the spline figure and save PNG, PDF, and SVG.

    Args:
        segments (list[list[np.ndarray]]): Four control points per segment.
    """
    fig = plt.figure(figsize=(8, 8), facecolor="white")
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.set_facecolor("white")

    # Shaded sphere.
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
        p = front(np.stack([np.cos(s) * np.cos(lon), np.cos(s) * np.sin(lon), np.sin(s)], -1))
        ax.plot(*p.T, color="#9aa7bb", lw=0.5, alpha=0.6, zorder=1)
        p = front(np.stack([-np.cos(s) * np.cos(lon), -np.cos(s) * np.sin(lon), np.sin(s)], -1))
        ax.plot(*p.T, color="#9aa7bb", lw=0.5, alpha=0.6, zorder=1)

    curve_c, knot_c, handle_c = "#1f3a93", "#0b1a4a", "#e07a1f"

    # Spline curve.
    for seg in segments:
        pts = np.stack([de_casteljau(seg, u)[-1][0] for u in np.linspace(0, 1, 120)])
        ax.plot(*lift(pts).T, color=curve_c, lw=3.0, solid_capstyle="round", zorder=3)

    # Handle points.
    handles = np.stack([h for seg in segments for h in (seg[1], seg[2])])
    ax.scatter(*lift(handles).T, s=34, facecolor="white", edgecolor=handle_c, linewidth=1.6, depthshade=False, zorder=5)

    # Knots.
    knots = np.stack([segments[0][0]] + [seg[3] for seg in segments])
    ax.scatter(*lift(knots).T, s=70, color=knot_c, edgecolor="white", linewidth=1.2, depthshade=False, zorder=6)

    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect((1, 1, 1))
    lim = 0.72
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim), ax.set_zlim(-lim, lim)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"sphere_spline.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    segs = build_spline()
    check(segs)
    draw(segs)
