"""H42 summary: the knot step |q_1 - q_0| by group, and the far-off and success counts of the base run and the 2 caps.

Run from the repo root after scripts/diagnose_joint_durations.py:
    uv run python scripts/plot_h42_summary.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIR = Path("docs/tool_hang/h42")
VARIANTS = (("base", "base"), ("v0cap0.99", "v0 cap (p99)"), ("ratiocap2", "ratio cap 2"))
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def cdf(ax, v, label, color):
    """Plot the empirical CDF of finite values.

    Args:
        ax (plt.Axes): Target axes.
        v (np.ndarray): Values, shape (N,).
        label (str): Legend label.
        color (str): Line color.

    Returns:
        None: Nothing.
    """
    v = np.sort(v[np.isfinite(v)])
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), lw=2, color=color, label=f"{label} (n={len(v)})")


def main():
    d = {k: np.load(DIR / f"h41_joint_1254000_{k}.npz") for k, _ in VARIANTS}
    b = d["base"]
    ep, rel, far = b["ep"], b["rel"], b["far"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

    cdf(ax[0], b["ref_knot_mm"], "training windows", COLORS[0])
    cdf(ax[0], b["knot_mm"][~far[ep]], "normal episodes", COLORS[1])
    cdf(ax[0], b["knot_mm"][far[ep] & (rel <= 0) & (rel >= -20)], "far: last 21 calls to the event", COLORS[2])
    ax[0].set_xscale("log")
    ax[0].set_xlabel("|q_1 - q_0| per call (mm)")
    ax[0].set_ylabel("CDF")
    ax[0].set_title("base run: knot step per call", loc="left")
    ax[0].legend(fontsize=8, frameon=False)

    x = np.arange(len(VARIANTS))
    counts = [(d[k]["far"].sum(), d[k]["success"].sum(), d[k]["success"][~d[k]["far"]].sum()) for k, _ in VARIANTS]
    for j, (name, color) in enumerate(zip(("far-off", "success", "success in non-far"), COLORS)):
        bars = ax[1].bar(x + (j - 1) * 0.26, [c[j] for c in counts], 0.24, color=color, label=name)
        ax[1].bar_label(bars, fontsize=8)
    ax[1].set_xticks(x, [label for _, label in VARIANTS])
    ax[1].set_ylabel("episodes of 50 (±7 at 50 episodes)")
    ax[1].set_title("same 50 test seeds (caps change later keys)", loc="left")
    ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DIR / "h42_summary.png", dpi=120)


if __name__ == "__main__":
    main()
