"""H40: plot the spline gripper near a switch and its margin |g| at the commands next to each switch.

Run from the repo root:
    uv run python scripts/plot_gripper_offline.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fit_gripper import single_grid

COLORS = {"raw": "#2a78d6", "tanh": "#eb6834"}


def margins(results, name):
    """Return |g| at the last old and first new command of every raw switch.

    Args:
        results (dict): Output of single_grid.
        name (str): Target name.

    Returns:
        np.ndarray: Margins, shape (2 S,).
    """
    return np.concatenate([np.abs(r[name]["g"][np.r_[r[name]["j"] - 1, r[name]["j"]]]) for r, _ in results.values()])


def main():
    """Fit the single-grid set and draw the two panels.

    Args:
        None: Nothing.

    Returns:
        None: Nothing.
    """
    path = Path("data/robomimic/datasets/tool_hang/ph/bezier_h34_rest_c2.5_S.hdf5")
    out = Path("docs/tool_hang/h40_gripper_offline.png")
    results = single_grid(path, 0.05)
    demo = next(iter(results))
    stats, h = results[demo]
    t = 0.05 * np.arange(1, len(stats["raw"]["g"]) + 1)
    tau = np.concatenate([[0.0], np.cumsum(h)])
    j = stats["raw"]["j"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for a, s in zip(ax[:2], j[:2]):
        w = (t > t[s] - 1.0) & (t < t[s] + 1.0)
        # The raw command is ±1 at the open/close level; the spline is the fitted channel at the same 20 Hz times.
        raw = np.where(stats["raw"]["hat"] > 0, 1.0, -1.0)
        a.step(t[w], raw[w], where="mid", color="k", lw=1, label="raw command (= thresholded spline)")
        for name in ("raw", "tanh"):
            a.plot(t[w], stats[name]["g"][w], "o-", ms=3, color=COLORS[name], label=f"spline g(t), target {name}")
        for x in tau[(tau > t[s] - 1.0) & (tau < t[s] + 1.0)]:
            a.axvline(x, color="0.8", lw=0.8, zorder=0)
        a.axhline(0, color="0.5", lw=0.8, ls="--")
        a.set(title=f"{demo}, switch at t = {t[s]:.2f} s (grey: knots)", xlabel="t (s)", ylabel="gripper")
    ax[0].legend(fontsize=8)
    bins = np.linspace(0, 1.4, 29)
    for name in ("raw", "tanh"):
        m = margins(results, name)
        ax[2].hist(m, bins=bins, alpha=0.6, color=COLORS[name],
                   label=f"{name}: min {m.min():.3f}, p5 {np.percentile(m, 5):.2f}, median {np.median(m):.2f}")
    ax[2].set(title="|g| at the 2 commands next to each switch\n(200 demos, 818 switches)",
              xlabel="|g|", ylabel="commands")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
