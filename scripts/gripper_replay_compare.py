"""H40: compare two screen_replay.py results paired by demo and seed, and plot them with the offline gripper statistics.

Run from the repo root (the first JSON is the reference):
    uv run python scripts/gripper_replay_compare.py docs/tool_hang/screening/h34_rest_c2.5_robust.json \
        docs/tool_hang/screening/h40_grip_tanh_robust.json --offline docs/tool_hang/h40/h40_offline.npz \
        --out docs/tool_hang/h40_gripper_spline.png
Without --offline (or --out), it only prints the paired table; use that for the determinism check of a rerun subset.
"""

import argparse
import json
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = ("success_in_actions", "success_with_hold", "frame_assembled", "tool_on_frame")
LABELS = ("0-hold", "60-hold", "frame_assembled", "tool_on_frame")


def mcnemar(b, c):
    """Return the two-sided exact McNemar p-value.

    Args:
        b (int): Pairs where only the reference succeeds.
        c (int): Pairs where only the candidate succeeds.

    Returns:
        float: p-value.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(ref_path, new_path):
    """Pair two replay results by (demo, seed) and compute the rates and McNemar p per metric.

    Args:
        ref_path (Path): Reference JSON of screen_replay.py.
        new_path (Path): Candidate JSON of screen_replay.py.

    Returns:
        dict: metric -> (reference rate, candidate rate, only-reference count, only-candidate count, p), plus "n".
    """
    ref = {(r["demo"], r["seed"]): r for r in json.loads(Path(ref_path).read_text())["runs"]}
    new = {(r["demo"], r["seed"]): r for r in json.loads(Path(new_path).read_text())["runs"]}
    keys = sorted(ref.keys() & new.keys(), key=lambda k: (int(k[0].split("_")[1]), k[1]))
    out = {"n": len(keys)}
    for m in METRICS:
        a = np.array([ref[k][m] for k in keys], bool)
        b = np.array([new[k][m] for k in keys], bool)
        only_ref, only_new = int((a & ~b).sum()), int((~a & b).sum())
        out[m] = (a.mean(), b.mean(), only_ref, only_new, mcnemar(only_ref, only_new))
    return out


def plot(table, offline, out):
    """Draw the example spline, the switch-time error histogram, and the paired replay rates.

    Args:
        table (dict): Output of paired.
        offline (Path): npz of fit_gripper.py.
        out (Path): PNG path.

    Returns:
        None: Nothing.
    """
    d = np.load(offline)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    # Example: zoom on the first switch of the example demo.
    t, raw = d["single_example_t"], d["single_example_raw"]
    j = np.flatnonzero(np.diff(raw))[0] + 1
    window = (t > t[j] - 1.5) & (t < t[j] + 1.5)
    ax[0].step(t[window], raw[window], where="post", color="k", label="raw command")
    for name, color in (("raw", "#2a78d6"), ("tanh", "#eb6834")):
        ax[0].plot(t[window], d[f"single_example_g_{name}"][window], "o-", ms=3, color=color, label=f"spline g(t), target {name}")
    tau = d["single_example_tau"]
    for x in tau[(tau > t[j] - 1.5) & (tau < t[j] + 1.5)]:
        ax[0].axvline(x, color="0.8", lw=0.8, zorder=0)
    ax[0].axhline(0, color="0.5", lw=0.8, ls="--")
    ax[0].set(title=f"{d['example_demo']}: first switch (grey: knots)", xlabel="t (s)", ylabel="gripper")
    ax[0].legend(fontsize=8)
    # Switch-time errors of both targets, all 200 demos (single grid).
    bins = np.arange(-5.5, 6.5)
    for name, color in (("raw", "#2a78d6"), ("tanh", "#eb6834")):
        err = d[f"single_{name}_err"]
        extra = d[f"single_{name}_extra"]
        ax[1].hist(err[~np.isnan(err)], bins=bins, alpha=0.6, color=color,
                   label=f"{name}: missed {int(np.isnan(err).sum())}, extra {int(extra.sum())}")
    ax[1].set(title="Switch time error, spline - raw (200 demos)", xlabel="command steps (50 ms)", ylabel="switches")
    ax[1].legend(fontsize=8)
    # Paired replay rates.
    x = np.arange(len(METRICS))
    ref = [table[m][0] for m in METRICS]
    new = [table[m][1] for m in METRICS]
    ax[2].bar(x - 0.2, ref, 0.4, color="0.6", label="fit poses + raw gripper")
    ax[2].bar(x + 0.2, new, 0.4, color="#eb6834", label="fit poses + spline gripper")
    for i, m in enumerate(METRICS):
        ax[2].text(i, max(ref[i], new[i]) + 0.02, f"p={table[m][4]:.2f}", ha="center", fontsize=8)
    ax[2].set(xticks=x, xticklabels=LABELS, ylim=(0, 1), title=f"Replay, paired (n = {table['n']})", ylabel="rate")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


def main():
    """Print the paired table and optionally plot it.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--offline", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = paired(args.reference, args.candidate)
    print(f"{table['n']} pairs")
    for m, label in zip(METRICS, LABELS):
        r, c, b, n, p = table[m]
        print(f"{label:16s} ref {100 * r:5.1f}%  cand {100 * c:5.1f}%  diff {100 * (c - r):+5.1f} pp  "
              f"only ref {b:3d}  only cand {n:3d}  p {p:.3f}")
    if args.offline and args.out:
        plot(table, args.offline, args.out)


if __name__ == "__main__":
    main()
