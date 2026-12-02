"""Title-slide visual: a C1 cubic Bezier spline on S^2 with reflected handles at the joints (after Hanik et al. 2020, Fig. 1 right)."""

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sphere_de_casteljau import arc, camera_frame, label, save, sphere_axes  # noqa: E402
from sphere_spline import de_casteljau, lift, s2_exp, s2_log  # noqa: E402

DURATIONS = np.array([1.0, 0.5, 1.0])  # rho = 2 at q1 and 0.5 at q2
KNOTS_XY = [(0.30, 0.60), (-0.45, 0.10), (0.40, -0.15), (0.32, -0.66)]  # camera tangent plane, radians
VEL_XY = [(-1.0, -0.1), (0.0, -1.5), (1.0, 0.15), (-0.5, -0.6)]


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
