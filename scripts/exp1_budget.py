"""Compare parameter budgets and h_min hit rates of S-fit (c sweep) against BSP-10D, BSP-9D, and raw."""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from bezier_rfm.fitting.density import CONTROL_DT, speed_weight
from bezier_rfm.fitting.knots import clock_h


def s_fit_budget(actions_path, start_path, c_values, h_min, lengths):
    """Compute S-fit segment rates, parameter counts, and h_min clamp fractions over all demos.

    Args:
        actions_path (Path): Path to raw low_dim_abs.hdf5.
        start_path (Path): Path to low_dim_abs_q0start.hdf5 for rest-start q_0.
        c_values (list): List of clock constants c to evaluate.
        h_min (float): Minimum segment duration, s.
        lengths (tuple): Lever lengths for angular speed weight, m.

    Returns:
        list: Summary dicts, one per c value.
    """
    with h5py.File(actions_path, "r") as fa, h5py.File(start_path, "r") as fs:
        demos = sorted(fa["data"].keys(), key=lambda k: int(k.split("_")[1]))
        weights = []
        durations = []
        for name in demos:
            raw = fa[f"data/{name}/actions"][:]
            start = fs[f"data/{name}/actions"][0]
            aug = np.concatenate([start[None], raw])
            weights.append(speed_weight(aug, lengths=lengths))
            durations.append(CONTROL_DT * len(raw))

    rows = []
    for c in c_values:
        seg_rates, pose_t_rates, tot_rates, t3_meds = [], [], [], []
        total_segs = 0
        clamped_segs = 0
        for w, dur in zip(weights, durations):
            h = clock_h(w, c, h_min)
            k = len(h)
            total_segs += k
            clamped_segs += int(np.sum(h <= h_min + 1e-3))
            seg_rates.append(k / dur)
            # Rest-start C1 manifold Bezier: 2K - 1 free poses (6 scalars each) + K durations = 13K - 6 pose+time scalars.
            pose_t_rates.append((13 * k - 6) / dur)
            # Adding the H40 1D Bezier gripper spline adds 2K - 1 free gripper scalars -> 15K - 7 total scalars.
            tot_rates.append((15 * k - 7) / dur)
            if k >= 3:
                t3_meds.append(float(np.median(h[:-2] + h[1:-1] + h[2:])))
        rows.append({
            "c": float(c),
            "h_min": float(h_min),
            "total_segs": int(total_segs),
            "clamp_pct": float(100.0 * clamped_segs / total_segs),
            "seg_per_s_med": float(np.median(seg_rates)),
            "seg_per_s_mean": float(np.mean(seg_rates)),
            "pose_t_scal_med": float(np.median(pose_t_rates)),
            "pose_t_scal_mean": float(np.mean(pose_t_rates)),
            "tot_scal_med": float(np.median(tot_rates)),
            "tot_scal_mean": float(np.mean(tot_rates)),
            "t3_med_s": float(np.median(t3_meds)),
        })
    return rows


def bsp_budget_rows(summary_path):
    """Aggregate BSP-10D and BSP-9D parameter budgets from bsp_fits_summary.json.

    Args:
        summary_path (Path): Path to bsp_fits_summary.json written by fit_bsp.py.

    Returns:
        dict: Variant name ("10d" or "9d") to list of summary dicts sorted by eps descending.
    """
    raw = json.loads(summary_path.read_text())
    out = {}
    for variant, eps_map in raw["fits"].items():
        rows = []
        for tag, payload in sorted(eps_map.items(), key=lambda kv: float(kv[0]), reverse=True):
            diags = list(payload["demos"].values())
            rows.append({
                "eps": float(tag),
                "converged": int(sum(d["converged"] for d in diags)),
                "seg_per_s_med": float(np.median([d["seg_per_s"] for d in diags])),
                "seg_per_s_mean": float(np.mean([d["seg_per_s"] for d in diags])),
                "pose_t_scal_med": float(np.median([d["pose_time_scalars_per_s"] for d in diags])),
                "pose_t_scal_mean": float(np.mean([d["pose_time_scalars_per_s"] for d in diags])),
                "tot_scal_med": float(np.median([d["total_scalars_per_s"] for d in diags])),
                "pos_rms_mm_med": float(1000.0 * np.median([d["pos_rms_m"] for d in diags])),
                "rot_rms_deg_med": float(np.degrees(np.median([d["rot_rms_rad"] for d in diags]))),
            })
        out[variant] = rows
    return out


def plot_budget(s_rows, bsp_rows, out_path):
    """Plot S-fit h_min clamp curve and parameter budget comparison against BSP-10D, BSP-9D, and raw.

    Args:
        s_rows (list): S-fit summary rows.
        bsp_rows (dict): BSP summary rows keyed by variant.
        out_path (Path): Output PNG path.

    Returns:
        None: Writes the plot file.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: S-fit clamp % and pose+time scalars/s vs c.
    ax = axes[0]
    cs = [r["c"] for r in s_rows]
    clamps = [r["clamp_pct"] for r in s_rows]
    scals = [r["pose_t_scal_med"] for r in s_rows]
    ax.plot(cs, clamps, "o-", color="#1f77b4", linewidth=2, label="h_min clamp (%)")
    ax.axhline(10.0, color="#d62728", linestyle="--", linewidth=1.3, label="10% clamp cap")
    ax.set_xlabel("Clock constant c")
    ax.set_ylabel(f"Segments clamped at h_min = {s_rows[0]['h_min']:g} s (%)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(cs, scals, "s--", color="#2ca02c", linewidth=1.8, label="S-fit pose+time scalars/s")
    ax2.set_ylabel("Median pose+time scalars/s", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax.set_title("S-fit: h_min clamping and parameter rate vs c")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    # Right: BSP-10D and BSP-9D pose+time scalars/s across max_error, with S-fit feasible band and raw.
    ax = axes[1]
    for variant, color, marker, label in [
        ("10d", "#ff7f0e", "o-", "BSP-10D (pos+rot6d+grip)"),
        ("9d", "#9467bd", "^-", "BSP-9D (pos+rot6d only)"),
    ]:
        rows = bsp_rows[variant]
        eps = [r["eps"] for r in rows]
        y = [r["pose_t_scal_med"] for r in rows]
        ax.plot(eps, y, marker, color=color, linewidth=2, label=label)
        for e, val in zip(eps, y):
            if e in (0.002, 0.01, 0.05):
                ax.annotate(f"{val:.0f}", (e, val), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=color)

    feasible = [r for r in s_rows if r["clamp_pct"] <= 10.0]
    lo = min(r["pose_t_scal_med"] for r in feasible)
    hi = max(r["pose_t_scal_med"] for r in feasible)
    ax.axhspan(lo, hi, color="#2ca02c", alpha=0.16, label=f"S-fit (clamp <= 10%): {lo:.0f}-{hi:.0f} scal/s")
    ax.axhline(120.0, color="black", linestyle=":", linewidth=1.4, label="Raw 6D pose (120 scal/s)")
    ax.axhline(180.0, color="gray", linestyle="--", linewidth=1.2, label="Raw 9D pos+rot6d (180 scal/s)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("BSP max_error tolerance (log scale, stricter -> right)")
    ax.set_ylabel("Median pose+time scalars/s")
    ax.set_title("Parameter rate: BSP tolerances vs S-fit feasible range")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    """Print parameter budget tables for S-fit and BSP and save the comparison plot.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, default=root / "low_dim_abs.hdf5")
    parser.add_argument("--start", type=Path, default=root / "low_dim_abs_q0start.hdf5")
    parser.add_argument("--bsp-summary", type=Path, default=Path("docs/tool_hang/exp1_bsp/bsp_fits_summary.json"))
    parser.add_argument("--c", type=float, nargs="+", default=[3.5, 3.0, 2.5, 2.4, 2.35, 2.3, 2.25, 2.2, 2.1, 2.0])
    parser.add_argument("--h-min", type=float, default=0.15)
    parser.add_argument("--lengths", type=float, nargs="+", default=[0.01, 0.165, 0.10])
    parser.add_argument("--out-plot", type=Path, default=Path("docs/tool_hang/exp1_bsp/budget_comparison.png"))
    parser.add_argument("--out-json", type=Path, default=Path("docs/tool_hang/exp1_bsp/budget_table.json"))
    args = parser.parse_args()

    s_rows = s_fit_budget(args.actions, args.start, args.c, args.h_min, tuple(args.lengths))
    bsp_rows = bsp_budget_rows(args.bsp_summary)

    print(f"\n=== S-fit budget sweep (rest-start, L=[0.01, 0.165, 0.10], h_min={args.h_min:g}s) ===")
    print(f"{'c':>5} | {'clamp%':>6} | {'seg/s med':>9} | {'pose+t scal/s':>13} | {'+grip scal/s':>12} | {'ratio vs 120':>12} | {'T3 med (s)':>10}")
    for r in s_rows:
        mark = " " if r["clamp_pct"] <= 10.0 else "*"
        print(
            f"{r['c']:5.2f} | {r['clamp_pct']:5.1f}%{mark}| {r['seg_per_s_med']:9.2f} | "
            f"{r['pose_t_scal_med']:13.1f} | {r['tot_scal_med']:12.1f} | "
            f"{120.0 / r['pose_t_scal_med']:11.2f}x | {r['t3_med_s']:10.3f}"
        )

    for variant in ("10d", "9d"):
        print(f"\n=== BSP-{variant.upper()} budget sweep (200 demos) ===")
        print(f"{'eps':>6} | {'conv':>7} | {'seg/s med':>9} | {'pose+t scal/s':>13} | {'tot scal/s':>10} | {'ratio vs 120':>12} | {'pos RMS mm':>10} | {'rot RMS deg':>11}")
        for r in bsp_rows[variant]:
            print(
                f"{r['eps']:6.3f} | {r['converged']:3d}/200 | {r['seg_per_s_med']:9.2f} | "
                f"{r['pose_t_scal_med']:13.1f} | {r['tot_scal_med']:10.1f} | "
                f"{120.0 / r['pose_t_scal_med']:11.2f}x | {r['pos_rms_mm_med']:10.2f} | {r['rot_rms_deg_med']:11.2f}"
            )

    plot_budget(s_rows, bsp_rows, args.out_plot)
    args.out_json.write_text(json.dumps({"s_fit": s_rows, "bsp": bsp_rows}, indent=1))
    print(f"\nSaved plot to {args.out_plot} and table to {args.out_json}")


if __name__ == "__main__":
    main()
