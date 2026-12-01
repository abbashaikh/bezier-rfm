"""H39: compare the Tool Hang phase funnels of several policies on the same starts.

Run from the repo root (the first file is the reference of the paired McNemar test):
    uv run python scripts/phase_funnel.py docs/tool_hang/h33/h30_1900000.npz \
        docs/tool_hang/h39/h36_full_1900000.npz --labels H30 h36 --out docs/tool_hang/h39_funnel.png
"""

import argparse
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PHASES = ("frame_grasp", "frame_assembled", "tool_grasp", "tool_hung")
MARGINAL = PHASES + ("success",)
# (event, given): rate of event among the episodes where given happened.
CONDITIONAL = (("frame_assembled", "frame_grasp"), ("tool_grasp", "frame_assembled"), ("tool_hung", "tool_grasp"),
               ("success", "tool_hung"), ("frame_drop_open", "frame_grasp"), ("frame_drop_closed", "frame_grasp"),
               ("tool_drop_open", "tool_grasp"), ("tool_drop_closed", "tool_grasp"))
MIN_OFF = 10  # steps (0.5 s); shorter off gaps of a grasp flag are contact flicker, not a drop
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def grasp_drop(flag, grip, until):
    """Return how a grasp ends when the next phase is never reached.

    Args:
        flag (np.ndarray): Grasp flag per step, shape (T,).
        grip (np.ndarray): Gripper command per step (> 0 closed), shape (T,).
        until (int): First step of the next phase, or T if it is never reached.

    Returns:
        str: "open" or "closed" (gripper command when the grasp ends), or None if there is no drop.
    """
    # A grasp that ends before a next phase that is reached later is the normal release, not a drop.
    on = np.flatnonzero(flag)
    if until < len(flag) or not len(on):
        return None
    off = ~flag[on[0]:].astype(bool)
    edges = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
    starts = edges[::2][edges[1::2] - edges[::2] >= MIN_OFF]
    if not len(starts):
        return None
    return "closed" if grip[on[0] + starts[0]] > 0 else "open"


def load(path):
    """Read the per-episode outcomes of one npz of scripts/failure_analysis.py.

    Args:
        path (Path): npz file.

    Returns:
        dict: start (str) -> (kind (str), outcome dict of bools), in file order.
    """
    d = np.load(path)
    eps = {}
    for i, start in enumerate(d["start"]):
        ph = d[f"{i}/phases"].astype(bool)
        first = [int(np.argmax(ph[:, k])) if ph[:, k].any() else len(ph) for k in range(len(PHASES))]
        r = {p: bool(ph[:, k].any()) for k, p in enumerate(PHASES)}
        grip = d[f"{i}/actions"][:, 6]
        r["success"] = bool(d["success"][i])
        for obj, k in (("frame", 0), ("tool", 2)):
            drop = grasp_drop(ph[:, k], grip, first[k + 1])
            r[f"{obj}_drop_open"], r[f"{obj}_drop_closed"] = drop == "open", drop == "closed"
        eps[str(start)] = (str(d["kind"][i]), r)
    return eps


def wilson(k, n, z=1.96):
    """Return the Wilson score interval of a binomial rate.

    Args:
        k (int): Successes.
        n (int): Trials.
        z (float): Normal quantile.

    Returns:
        tuple: Lower and upper bound (float).
    """
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(a, b):
    """Return the exact two-sided McNemar p-value of two paired boolean arrays.

    Args:
        a (np.ndarray): Outcomes of the reference, shape (n,).
        b (np.ndarray): Outcomes of the other policy, shape (n,).

    Returns:
        float: p-value.
    """
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)


def rates(outcomes, starts):
    """Count the marginal and conditional rates of one policy on a list of starts.

    Args:
        outcomes (dict): Output of load.
        starts (list): Start keys.

    Returns:
        dict: name -> (k, n) for MARGINAL names and "event | given" names.
    """
    rs = [outcomes[s][1] for s in starts]
    out = {m: (sum(r[m] for r in rs), len(rs)) for m in MARGINAL}
    for ev, given in CONDITIONAL:
        sel = [r for r in rs if r[given]]
        out[f"{ev} | {given}"] = (sum(r[ev] for r in sel), len(sel))
    return out


def table(runs, labels, starts, title):
    """Print the rates of all policies on one group of starts.

    Args:
        runs (list): Output of load, one per policy.
        labels (list): Policy names.
        starts (list): Start keys present in all runs.
        title (str): Group name.

    Returns:
        list: Output of rates, one per policy.
    """
    counts = [rates(r, starts) for r in runs]
    print(f"\n{title} ({len(starts)} episodes)")
    print(f"{'':36s}" + "".join(f"{lab:>26s}" for lab in labels) + "".join(f"{'p vs ' + labels[0]:>12s}"
                                                                          for _ in labels[1:]))
    for name in counts[0]:
        line = f"{name:36s}"
        for c in counts:
            k, n = c[name]
            lo, hi = wilson(k, n)
            cell = f"{k}/{n} {k / n if n else float('nan'):.2f} [{lo:.2f},{hi:.2f}]"
            line += f"{cell:>26s}"
        if name in MARGINAL:
            ref = np.array([runs[0][s][1][name] for s in starts])
            line += "".join(f"{mcnemar(ref, np.array([r[s][1][name] for s in starts])):12.3f}" for r in runs[1:])
        print(line)
    return counts


def plot(counts, labels, title, out):
    """Plot grouped bars of the marginal and conditional rates with Wilson intervals.

    Args:
        counts (list): Output of rates, one per policy.
        labels (list): Policy names.
        title (str): Figure title.
        out (Path): Output png.

    Returns:
        None: Nothing.
    """
    names = [list(MARGINAL), [f"{ev} | {g}" for ev, g in CONDITIONAL]]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [5, 8]})
    w = 0.8 / len(counts)
    for ax, ns, sub in zip(axes, names, ("reached at least once", "rate among episodes with the event after |")):
        x = np.arange(len(ns))
        for j, (c, lab) in enumerate(zip(counts, labels)):
            k = np.array([c[n][0] for n in ns])
            n = np.array([c[n][1] for n in ns])
            p = np.divide(k, n, out=np.full(len(ns), np.nan), where=n > 0)
            ci = np.array([wilson(a, b) for a, b in zip(k, n)]).T
            xs = x + (j - (len(counts) - 1) / 2) * w
            ax.bar(xs, p, w * 0.92, color=COLORS[j], label=lab)
            ax.errorbar(xs, p, yerr=[p - ci[0], ci[1] - p], fmt="none", ecolor="#52514e", elinewidth=1, capsize=2)
            for xi, pi, top in zip(xs, p, ci[1]):
                ax.text(xi, top + 0.01, f"{pi:.2f}", ha="center", va="bottom", fontsize=7, color="#52514e")
        ax.set_xticks(x, [n.replace(" | ", "\n| ") for n in ns], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_title(sub, fontsize=10)
        ax.grid(axis="y", color="#e5e5e2", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("rate (95 % Wilson interval)")
    axes[0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+", type=Path, help="files of scripts/failure_analysis.py; the first is the reference")
    ap.add_argument("--labels", nargs="+", help="policy names (default: file stems)")
    ap.add_argument("--n-first", type=int, default=50, help="size of the first test group")
    ap.add_argument("--out", type=Path, default=Path("docs/tool_hang/h39_funnel.png"))
    args = ap.parse_args()
    labels = args.labels or [p.stem for p in args.npz]
    runs = [load(p) for p in args.npz]
    groups = {}
    for kind in ("test", "train"):
        # Starts in the order of the reference file, kept only if every run has them.
        groups[kind] = [s for s, (k, _) in runs[0].items() if k == kind and all(s in r for r in runs)]
    table(runs, labels, groups["test"][:args.n_first], f"test, first {args.n_first}")
    counts = table(runs, labels, groups["test"], "test, all")
    table(runs, labels, groups["train"], "train")
    plot(counts, labels, f"Tool Hang phase funnel, {len(groups['test'])} test placements", args.out)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
