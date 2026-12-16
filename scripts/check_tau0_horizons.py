"""H61 offline check: Compare executed horizon n_plan by Tool Hang phase and h0 predictability
for fresh-from-t_now (tau0 = 0) S-fit knot placement vs. current single-grid s_h010_c1.8.

Run from the repo root:
    uv run python scripts/check_tau0_horizons.py
"""

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.fitting.density import speed_weight
from bezier_rfm.fitting.knots import CONTROL_DT, clock_h
from bezier_rfm.fitting.tail import brake_and_hold

STAGE_NAMES = ("grasp frame", "assemble frame", "grasp tool", "hang tool")
H_MIN = 0.10
MAX_STEPS = 20


def demo_clock(actions, c, h_min=H_MIN, k_pad=5):
    """Build the brake-and-hold augmented speed clock s(t) for one demo.

    Args:
        actions (np.ndarray): Raw demo actions, shape (L, 7).
        c (float): Speed clock constant.
        h_min (float): Minimum segment duration, s.
        k_pad (int): Minimum clock ticks guaranteed past the last raw frame.

    Returns:
        tuple: Times t (M,), cumulative clock s (M,), and raw length L.
    """
    n_raw = len(actions)
    n_hold = max(12, int(np.ceil(k_pad * h_min / CONTROL_DT)) + 4)
    while True:
        aug, _ = brake_and_hold(actions, n_hold)
        w = speed_weight(aug, lengths=None)
        rate = np.minimum(w, c / h_min) / c
        s = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * CONTROL_DT)])
        if s[-1] - s[n_raw - 1] >= k_pad + 0.5:
            break
        n_hold += 10
    return CONTROL_DT * np.arange(len(aug)), s, n_raw


def fresh_horizons(actions, c, m_exec, h_min=H_MIN):
    """Compute fresh-from-t_now (tau0=0) first-segment duration h0 and executed steps n_plan.

    Args:
        actions (np.ndarray): Raw demo actions, shape (L, 7).
        c (float): Speed clock constant.
        m_exec (int): Number of executed segments.
        h_min (float): Minimum segment duration, s.

    Returns:
        tuple: h0 (L - 1,) in s, t_exec (L - 1,) in s, and n_plan (L - 1,) in steps.
    """
    t, s, n_raw = demo_clock(actions, c, h_min=h_min, k_pad=m_exec + 2)
    idx = np.arange(n_raw - 1)
    s0 = s[idx]
    t0 = t[idx]
    h0 = np.interp(s0 + 1.0, s, t) - t0
    t_exec = np.interp(s0 + float(m_exec), s, t) - t0
    n_plan = np.clip(np.floor(t_exec / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
    return h0, t_exec, n_plan


def single_grid_horizons(actions, c=1.8, m_exec=3, h_min=H_MIN):
    """Compute current single-grid (t0=0) h0, tau0, and n_plan for every frame of one demo.

    Args:
        actions (np.ndarray): Raw demo actions, shape (L, 7).
        c (float): Speed clock constant.
        m_exec (int): Number of executed segments.
        h_min (float): Minimum segment duration, s.

    Returns:
        tuple: h0 (L - 1,) in s, tau0 (L - 1,) in s, and n_plan (L - 1,) in steps.
    """
    n_raw = len(actions)
    n_hold = 16
    while True:
        aug, _ = brake_and_hold(actions, n_hold)
        h = clock_h(speed_weight(aug, lengths=None), c, h_min)
        t_knot = np.r_[0.0, np.cumsum(h)]
        t_end = CONTROL_DT * (n_raw - 1)
        if np.sum(t_knot >= t_end - 1e-9) >= m_exec + 2:
            break
        n_hold += 10
    t_now = CONTROL_DT * np.arange(n_raw - 1)
    j = np.searchsorted(t_knot, t_now + 1e-9, side="right") - 1
    tau0 = t_knot[j] - t_now
    h0 = h[j]
    t_exec = tau0 + np.array([h[jj : jj + m_exec].sum() for jj in j])
    n_plan = np.clip(np.floor(t_exec / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
    return h0, tau0, n_plan


def main():
    out_dir = Path("docs/tool_hang/h61")
    out_dir.mkdir(parents=True, exist_ok=True)
    demos = cl.load_demos("data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5")
    cached = np.load("docs/tool_hang/h59/demo_phases.npz")
    labeled_ids = [17, 87, 130, 153, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    configs = [
        ("single-grid c=1.8 M=3", "single", 1.8, 3),
        ("tau0=0 c=1.8 M=3", "fresh", 1.8, 3),
        ("tau0=0 c=1.8 M=2", "fresh", 1.8, 2),
        ("tau0=0 c=1.5 M=3", "fresh", 1.5, 3),
        ("tau0=0 c=1.4 M=3", "fresh", 1.4, 3),
    ]

    # 1. All-200-demo overall n_plan stats + 14-demo phase-stratified n_plan stats.
    stages_14 = np.concatenate([cached[f"demo_{did}"] for did in labeled_ids])
    summary = {}
    phase_data = {}

    print("=== Executed horizon n_plan (20 Hz steps; DP-T = 8) ===")
    for label, mode, c, m_exec in configs:
        all_n, all_h0 = [], []
        n_14_list = []
        for did, d in enumerate(demos):
            if mode == "single":
                h0, _, npl = single_grid_horizons(d["actions"], c=c, m_exec=m_exec)
            else:
                h0, _, npl = fresh_horizons(d["actions"], c=c, m_exec=m_exec)
            all_n.append(npl)
            all_h0.append(h0)
            if did in labeled_ids:
                n_14_list.append((did, npl))
        n_all = np.concatenate(all_n)
        h0_all = np.concatenate(all_h0)
        n_14_map = dict(n_14_list)
        n_14 = np.concatenate([n_14_map[did] for did in labeled_ids])
        phase_data[label] = n_14

        per_phase = {}
        p_str = []
        for s, sname in enumerate(STAGE_NAMES):
            vals = n_14[stages_14 == s]
            per_phase[sname] = {
                "med": float(np.median(vals)),
                "mean": float(vals.mean()),
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
            }
            p_str.append(f"{sname[:8]}={np.median(vals):.0f}({vals.mean():.1f})")
        summary[label] = {
            "all200_med": float(np.median(n_all)),
            "all200_mean": float(n_all.mean()),
            "all200_p10": float(np.percentile(n_all, 10)),
            "all200_p90": float(np.percentile(n_all, 90)),
            "all200_h0_med": float(np.median(h0_all)),
            "per_phase": per_phase,
        }
        print(
            f"  {label:24s} | all200 med={np.median(n_all):4.1f} mean={n_all.mean():4.1f} [p10={np.percentile(n_all,10):3.0f}, p90={np.percentile(n_all,90):3.0f}] | "
            + "  ".join(p_str)
        )

    # 2. Quick h0 predictability check (kNN on normalized (obs_{t-1}, obs_t)) on 200 demos: val vs train split.
    val_ids = {17, 87, 130, 153}
    obs_tr, obs_va = [], []
    h0_sg_tr, h0_sg_va = [], []
    h0_fr_tr, h0_fr_va = [], []
    for did, d in enumerate(demos):
        o = d["obs"]
        oi, _ = cl.chunk_index(len(o))
        feat = o[oi].reshape(len(oi), -1)
        h_sg, _, _ = single_grid_horizons(d["actions"], c=1.8, m_exec=3)
        h_fr, _, _ = fresh_horizons(d["actions"], c=1.8, m_exec=3)
        if did in val_ids:
            obs_va.append(feat)
            h0_sg_va.append(h_sg)
            h0_fr_va.append(h_fr)
        else:
            obs_tr.append(feat)
            h0_sg_tr.append(h_sg)
            h0_fr_tr.append(h_fr)
    x_tr = np.concatenate(obs_tr)
    x_va = np.concatenate(obs_va)
    mu, sd = x_tr.mean(0), np.maximum(x_tr.std(0), 1e-6)
    x_tr_n, x_va_n = (x_tr - mu) / sd, (x_va - mu) / sd

    tree = cKDTree(x_tr_n)
    dist, nbr = tree.query(x_va_n, k=15, workers=-1)
    weights = 1.0 / np.maximum(dist, 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)

    print("\n=== h0 predictability from (obs_{t-1}, obs_t) via 15-NN (4 val demos vs 196 train demos) ===")
    pred_summary = {}
    for name, y_tr, y_va in (
        ("single-grid c=1.8", np.concatenate(h0_sg_tr), np.concatenate(h0_sg_va)),
        ("tau0=0 c=1.8", np.concatenate(h0_fr_tr), np.concatenate(h0_fr_va)),
    ):
        log_y_hat = (weights * np.log(y_tr)[nbr]).sum(axis=1)
        y_hat = np.exp(log_y_hat)
        rel = np.abs(y_hat - y_va) / y_va
        r2 = 1.0 - np.sum((log_y_hat - np.log(y_va)) ** 2) / np.sum((np.log(y_va) - np.log(y_va).mean()) ** 2)
        pred_summary[name] = {"log_r2": float(r2), "rel_err_med": float(np.median(rel)), "rel_err_mean": float(rel.mean())}
        print(f"  {name:20s}: log-h0 R2={r2:.3f}, rel err med={np.median(rel):.3f}, mean={rel.mean():.3f}")

    summary["h0_predictability"] = pred_summary
    (out_dir / "tau0_horizons.json").write_text(json.dumps(summary, indent=2))

    # Plot n_plan by phase for each config with DP-T = 8 dashed line.
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(STAGE_NAMES))
    w = 0.16
    colors = ["#7f7f7f", "#d62728", "#2ca02c", "#1f77b4", "#ff7f0e"]
    for ci, (label, _, _, _) in enumerate(configs):
        n_14 = phase_data[label]
        meds = [np.median(n_14[stages_14 == s]) for s in range(4)]
        p10 = [np.percentile(n_14[stages_14 == s], 10) for s in range(4)]
        p90 = [np.percentile(n_14[stages_14 == s], 90) for s in range(4)]
        pos = x + (ci - 2) * w
        ax.bar(pos, meds, width=w, color=colors[ci], alpha=0.85, label=label)
        ax.errorbar(pos, meds, yerr=[np.array(meds) - np.array(p10), np.array(p90) - np.array(meds)],
                    fmt="none", ecolor="black", elinewidth=1.0, capsize=2)
    ax.axhline(8, color="black", linestyle="--", linewidth=1.2, label="DP-T executed horizon (8 steps)")
    ax.set_xticks(x)
    ax.set_xticklabels(STAGE_NAMES)
    ax.set_ylabel("Executed horizon n_plan (20 Hz steps)")
    ax.set_title("H61: Executed horizon by Tool Hang phase (bars = median, whiskers = p10–p90)")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_tau0_horizons.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
