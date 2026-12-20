"""Title-slide visual: a C1 cubic Bezier spline on S^2 with reflected handles at the joints (after Hanik et al. 2020, Fig. 1 right)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

OUT_DIR = Path(__file__).resolve().parents[2] / "figures" / "title"
ELEV, AZIM = 35.0, -60.0
plt.rcParams["mathtext.fontset"] = "cm"
DURATIONS = np.array([1.0, 0.5, 1.0])  # rho = 2 at q1 and 0.5 at q2
KNOTS_XY = [(0.30, 0.60), (-0.45, 0.10), (0.40, -0.15), (0.32, -0.66)]  # camera tangent plane, radians
VEL_XY = [(-1.0, -0.1), (0.0, -1.5), (1.0, 0.15), (-0.5, -0.6)]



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


def lift(p, r=1.004):
    """Scale points slightly off the sphere so they draw above the surface."""
    return np.asarray(p) * r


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


class Arrow3D(FancyArrowPatch):
    """Arrow between two 3D points, projected at draw time."""

    def __init__(self, a, b, **kwargs):
        super().__init__((0, 0), (0, 0), **kwargs)
        self._verts3d = np.stack([a, b]).T

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._verts3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


def build_spline():
    """Build segment control points from knots, screen velocities, and durations.

    Returns:
        tuple: Four control points per segment (list[list[np.ndarray]]) and knots (list[np.ndarray]).
    """
    c, right, up = camera_frame()

    def onto(p, xy):
        v = xy[0] * right + xy[1] * up
        return v - (v @ p) * p

    q = [s2_exp(c, onto(c, k)) for k in KNOTS_XY]
    vel = [onto(qk, vk) for qk, vk in zip(q, VEL_XY)]
    K = len(DURATIONS)
    H = [s2_exp(q[k], DURATIONS[k] * vel[k] / 3) for k in range(K)]
    segments = []
    for k in range(K):
        if k < K - 1:
            rho = DURATIONS[k] / DURATIONS[k + 1]
            b2 = s2_exp(q[k + 1], -rho * s2_log(q[k + 1], H[k + 1]))  # reflected handle
        else:
            b2 = s2_exp(q[K], -DURATIONS[K - 1] * vel[K] / 3)
        segments.append([q[k], H[k], b2, q[k + 1]])
    return segments, q


def check(segments):
    """Assert the physical-time velocities match at the inner knots.

    Args:
        segments (list[list[np.ndarray]]): Four control points per segment.
    """
    eps = 1e-6
    for k in range(len(segments) - 1):
        a, b = segments[k], segments[k + 1]
        v_in = (de_casteljau(a, 1)[-1][0] - de_casteljau(a, 1 - eps)[-1][0]) / (eps * DURATIONS[k])
        v_out = (de_casteljau(b, eps)[-1][0] - de_casteljau(b, 0)[-1][0]) / (eps * DURATIONS[k + 1])
        err = np.linalg.norm(v_in - v_out) / np.linalg.norm(v_in)
        print(f"q{k + 1}: rho = {DURATIONS[k] / DURATIONS[k + 1]:.2f}, rel velocity err = {err:.1e}")
        assert err < 1e-4


def draw(segments, q):
    """Render the spline figure and save PNG, PDF, and SVG.

    Args:
        segments (list[list[np.ndarray]]): Four control points per segment.
        q (list[np.ndarray]): Knots q0..qK, each shape (3,).
    """
    fig, ax = sphere_axes()
    curve_c, knot_c, handle_c, arm_c = "#1f3a93", "#0b1a4a", "#5f6b7a", "#e07a1f"

    for seg in segments:
        pts = np.stack([de_casteljau(seg, u)[-1][0] for u in np.linspace(0, 1, 160)])
        ax.plot(*lift(pts).T, color=curve_c, lw=3.0, solid_capstyle="round", zorder=3)

    # At each inner knot, arrows to the incoming and outgoing handles along one geodesic.
    for k in range(len(segments) - 1):
        for h in (segments[k][2], segments[k + 1][1]):
            pts = lift(arc(q[k + 1], h, 60), 1.006)
            ax.plot(*pts[:-2].T, color=arm_c, lw=2.2, zorder=4)
            ax.add_artist(Arrow3D(pts[-4], pts[-1], arrowstyle="-|>", mutation_scale=18, color=arm_c, lw=2.2,
                                  shrinkA=0, shrinkB=4, zorder=4))

    handles = [h for seg in segments for h in (seg[1], seg[2])]
    ax.scatter(*lift(np.stack(handles)).T, s=46, facecolor="white", edgecolor=handle_c, linewidth=1.6, depthshade=False, zorder=5)
    ax.scatter(*lift(np.stack(q)).T, s=70, color=knot_c, edgecolor="white", linewidth=1.2, depthshade=False, zorder=6)

    # Labels in the notation of the RSS2027 abstract: knots q_k, outgoing handles H_k, incoming handles b_{k,2}.
    for k, (p, off) in enumerate(zip(q, [(0.08, 0.04), (-0.09, 0.0), (0.0, 0.08), (0.08, -0.04)])):
        label(ax, p, rf"$\boldsymbol{{q}}_{k}$", off, knot_c)
    for k, (seg, off_h, off_b) in enumerate(zip(segments, [(0.0, 0.07), (0.09, 0.0), (0.0, 0.08)],
                                               [(-0.10, 0.0), (0.0, -0.08), (0.12, -0.03)])):
        label(ax, seg[1], rf"$\boldsymbol{{H}}_{k}$", off_h, handle_c)
        label(ax, seg[2], rf"$\boldsymbol{{b}}_{{{k},2}}$", off_b, handle_c)
    save(fig, "sphere_c1_spline")


if __name__ == "__main__":
    segs, knots = build_spline()
    check(segs)
    draw(segs, knots)
