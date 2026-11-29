"""Plot the loss curves of two-stage runs from metrics.jsonl: train per block, val and trainset probes per evaluation.

Run from the repo root:
    uv run python scripts/plot_two_stage.py --runs checkpoints/h36_pose checkpoints/h36_timing --out docs/tool_hang/h36_smoke.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

# Categorical slots 1-3 in fixed order: train, val, trainset.
COLORS = {"train": "#2a78d6", "val": "#eb6834", "trainset": "#1baf7a"}
PANELS = {
    "pose": [("pos", "loss"), ("rot", "loss"), ("total", "loss")],
    "timing": [("dur", "loss"), ("grip", "loss"), ("log_T", "loss"), ("total", "loss"), ("h_rel_err_median", "metric"),
               ("grip_acc", "metric")],
}


def load(run):
    """Read the config stage and the metric records of a run.

    Args:
        run (Path): Run directory.

    Returns:
        tuple: Stage name (str) and records (list of dict).
    """
    cfg = json.loads((run / "config.json").read_text())
    return cfg["stage"], [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def series(recs, key):
    """Return the steps and values of one metric key, skipping records without it.

    Args:
        recs (list): Metric records.
        key (str): Metric key.

    Returns:
        tuple: Steps (list) and values (list).
    """
    pts = [(r["trainer/step"], r[key]) for r in recs if key in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = [load(r) for r in args.runs]
    ncol = max(len(PANELS[s]) for s, _ in runs)
    fig, axes = plt.subplots(len(runs), ncol, figsize=(3.4 * ncol, 2.8 * len(runs)), squeeze=False)
    for row, (stage, recs) in enumerate(runs):
        for col in range(ncol):
            ax = axes[row, col]
            if col >= len(PANELS[stage]):
                ax.axis("off")
                continue
            name, kind = PANELS[stage][col]
            # The train loss total is the logged train/loss; the probes log loss/<term>.
            keys = {"val": f"val/loss/{name}", "trainset": f"trainset/loss/{name}"} if kind == "loss" else \
                {"val": f"val/{name}", "trainset": f"trainset/{name}"}
            if kind == "loss":
                keys = {"train": "train/loss" if name == "total" else f"train/{name}"} | keys
            for label, key in keys.items():
                x, y = series(recs, key)
                ax.plot(x, y, color=COLORS[label], lw=1.5, label=label, marker="o" if label != "train" else None,
                        ms=3)
            if kind == "loss":
                ax.set_yscale("log")
            ax.set_title(f"{stage}: {name}", fontsize=10)
            ax.set_xlabel("step", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25, lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[row, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
