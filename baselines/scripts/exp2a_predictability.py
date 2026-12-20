"""Experiment 2A: Compare out-of-sample predictability of h_0, T_3, and T_10 from causal observations across S-fit, E-fit, BSP-9D, and BSP-10D.

S-fit knots come from the current speed clock (linear speed only, no lever term) on the rest-start demo; E-fit gets the same K
per demo. BSP knots are read from the BSP-9D eps=0.015 and BSP-10D eps=0.03 fit files.

Run from the repo root:
    uv run python baselines/scripts/exp2a_predictability.py --c 1.5 --h-min 0.10 --workers 8
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import wilcoxon

from baselines.error_knots.knots import error_knots, euclidean_proxy
from bezier_rfm.fitting import CONTROL_DT
from bezier_rfm.fitting.density import speed_weight
from bezier_rfm.fitting.knots import clock_h


def load_observations(source_path):
    """Load 55D observation frames and causal step velocities for all 200 demos.

    Args:
        source_path (Path): Path to low_dim_v15.hdf5.

    Returns:
        dict: Demo name -> dict with frame (N, 55), v_vec (N, 3), w_vec (N, 3), v_mag (N,), w_mag (N,), grip (N, 2).
    """
    out = {}
    with h5py.File(source_path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        for name in demos:
            obs = f[f"data/{name}/obs"]
            obj = obs["object"][:].astype(np.float64)
            pos = obs["robot0_eef_pos"][:].astype(np.float64)
            rot = Rotation.from_quat(obs["robot0_eef_quat"][:].astype(np.float64)).as_matrix()
            r6 = rot[:, :2, :].reshape(-1, 6)
            grip = obs["robot0_gripper_qpos"][:].astype(np.float64)
            frame = np.hstack([obj, pos, r6, grip])

            n = len(pos)
            v_vec = np.zeros((n, 3), dtype=np.float64)
            v_vec[1:] = (pos[1:] - pos[:-1]) / CONTROL_DT
            w_vec = np.zeros((n, 3), dtype=np.float64)
            w_vec[1:] = Rotation.from_matrix(np.swapaxes(rot[:-1], 1, 2) @ rot[1:]).as_rotvec() / CONTROL_DT
            out[name] = {
                "frame": frame,
                "v_vec": v_vec,
                "w_vec": w_vec,
                "v_mag": np.linalg.norm(v_vec, axis=1),
                "w_mag": np.linalg.norm(w_vec, axis=1),
                "grip": grip,
            }
    return out


def _knot_job(job):
    """Compute one demo's rest-start S-fit knot durations from the speed clock, and E-fit durations with the same K.

    Args:
        job (tuple): Raw actions path, start actions path, demo name, c value, h_min.

    Returns:
        tuple: Demo name, S-fit durations h (s), shape (K,), and E-fit durations h (s), shape (K,).
    """
    raw_path, start_path, name, c_val, h_min = job
    with h5py.File(raw_path, "r") as fa, h5py.File(start_path, "r") as fs:
        raw = fa[f"data/{name}/actions"][:]
        start = fs[f"data/{name}/actions"][0]
    aug = np.concatenate([start[None], raw])
    h_s = clock_h(speed_weight(aug), c_val, h_min)
    return name, h_s, error_knots(euclidean_proxy(aug), len(h_s), h_min, allow_short=True)


def load_method_durations(root, demos, workers, c_val, h_min):
    """Load segment duration arrays h (s) for each compared method across all demos.

    Args:
        root (Path): Tool Hang PH dataset directory.
        demos (list): Ordered demo names.
        workers (int): Worker count for the S-fit and E-fit knot computation.
        c_val (float): Clock constant of S-fit.
        h_min (float): Shortest segment of S-fit and E-fit, s.

    Returns:
        dict: Method label -> dict mapping demo name to h (s), shape (K,).
    """
    methods = {}
    jobs = [(str(root / "low_dim_abs.hdf5"), str(root / "low_dim_abs_q0start.hdf5"), d, c_val, h_min) for d in demos]
    with Pool(workers) as pool:
        knots = pool.map(_knot_job, jobs)
    methods[s_label(c_val)] = {d: h_s for d, h_s, _ in knots}
    methods[f"E-fit c={c_val:g}"] = {d: h_e for d, _, h_e in knots}

    # BSP-9D eps=0.015 and BSP-10D eps=0.03
    for label, fname in [("BSP-9D eps=0.015", "bsp_9d_eps0.015.hdf5"), ("BSP-10D eps=0.03", "bsp_10d_eps0.03.hdf5")]:
        with h5py.File(root / "bsp_fits" / fname, "r") as f:
            methods[label] = {d: CONTROL_DT * np.diff(f[f"data/{d}/bsp/knots"][3:-3]).astype(np.float64) for d in demos}

    return methods


def s_label(c_val):
    """Return the label of the S-fit reference row."""
    return f"S-fit c={c_val:g}"


def build_samples(obs_map, h_map, demos):
    """Build causal feature matrices and log-duration targets at every valid knot (j <= K - 3).

    Args:
        obs_map (dict): Output of load_observations.
        h_map (dict): Demo name -> segment durations h (s).
        demos (list): Ordered demo names.

    Returns:
        dict: Arrays demo_id, x_kin (M, 4), x_full (M, 118), y_h0 (M,), y_t3 (M,), y_t10 (M,), has_t10 (M,).
    """
    demo_ids, x_kin, x_full, y_h0, y_t3, y_t10, has_t10 = [], [], [], [], [], [], []
    for d_idx, name in enumerate(demos):
        h = h_map[name]
        tau = np.concatenate([[0.0], np.cumsum(h)])
        ob = obs_map[name]
        n = len(ob["frame"])
        for j in range(len(h) - 2):
            idx = min(n - 1, max(0, int(np.floor(tau[j] / CONTROL_DT + 1e-9))))
            prev = max(0, idx - 1)
            demo_ids.append(d_idx)
            x_kin.append([ob["v_mag"][idx], ob["w_mag"][idx], ob["grip"][idx, 0], ob["grip"][idx, 1]])
            x_full.append(np.concatenate([
                ob["frame"][prev],
                ob["frame"][idx],
                ob["v_vec"][idx],
                ob["w_vec"][idx],
                [ob["v_mag"][idx], ob["w_mag"][idx]],
            ]))
            y_h0.append(np.log(h[j]))
            y_t3.append(np.log(h[j] + h[j + 1] + h[j + 2]))
            if j + 10 <= len(h):
                y_t10.append(np.log(np.sum(h[j : j + 10])))
                has_t10.append(True)
            else:
                y_t10.append(np.nan)
                has_t10.append(False)

    return {
        "demo_id": np.asarray(demo_ids, dtype=np.int32),
        "x_kin": np.asarray(x_kin, dtype=np.float32),
        "x_full": np.asarray(x_full, dtype=np.float32),
        "y_h0": np.asarray(y_h0, dtype=np.float64),
        "y_t3": np.asarray(y_t3, dtype=np.float64),
        "y_t10": np.asarray(y_t10, dtype=np.float64),
        "has_t10": np.asarray(has_t10, dtype=bool),
    }


def standardize(x_tr, x_te):
    """Standardize features using training mean and std, zeroing constant columns.

    Args:
        x_tr (np.ndarray): Training features, shape (N_tr, D).
        x_te (np.ndarray): Test features, shape (N_te, D).

    Returns:
        tuple: Standardized (x_tr, x_te) as float32 arrays.
    """
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((x_tr - mu) / sd).astype(np.float32), ((x_te - mu) / sd).astype(np.float32)


def predict_knn_tree(x_tr, y_tr, x_te, k=25):
    """Predict targets with adaptive Gaussian-weighted k-NN using a KD-tree (low-dim features).

    Args:
        x_tr (np.ndarray): Standardized training features, shape (N_tr, D).
        y_tr (np.ndarray): Training targets, shape (N_tr,).
        x_te (np.ndarray): Standardized test features, shape (N_te, D).
        k (int): Number of neighbors.

    Returns:
        np.ndarray: Predictions, shape (N_te,).
    """
    tree = cKDTree(x_tr)
    dists, idx = tree.query(x_te, k=k, workers=-1)
    bw = np.maximum(dists[:, -1:], 1e-6)
    w = np.exp(-0.5 * (dists / bw) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    return np.sum(w * y_tr[idx], axis=1)


def predict_knn_dense(x_tr, y_tr, x_te, k=25, batch=1024):
    """Predict targets with exact batched L2 k-NN (high-dim features).

    Args:
        x_tr (np.ndarray): Standardized training features, shape (N_tr, D).
        y_tr (np.ndarray): Training targets, shape (N_tr,).
        x_te (np.ndarray): Standardized test features, shape (N_te, D).
        k (int): Number of neighbors.
        batch (int): Query batch size.

    Returns:
        np.ndarray: Predictions, shape (N_te,).
    """
    tr_norm = np.sum(x_tr * x_tr, axis=1)
    preds = np.empty(len(x_te), dtype=np.float64)
    for start in range(0, len(x_te), batch):
        q = x_te[start : start + batch]
        d2 = np.maximum(0.0, np.sum(q * q, axis=1, keepdims=True) + tr_norm[None, :] - 2.0 * (q @ x_tr.T))
        idx = np.argpartition(d2, k, axis=1)[:, :k]
        top_d = np.sqrt(np.take_along_axis(d2, idx, axis=1))
        bw = np.maximum(np.max(top_d, axis=1, keepdims=True), 1e-6)
        w = np.exp(-0.5 * (top_d / bw) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        preds[start : start + batch] = np.sum(w * y_tr[idx], axis=1)
    return preds


def predict_rff_ridge(x_tr, y_tr, x_te, n_feat=1500, lam=10.0, seed=0):
    """Predict targets with Random Fourier Features RBF kernel ridge regression.

    Args:
        x_tr (np.ndarray): Standardized training features, shape (N_tr, D).
        y_tr (np.ndarray): Training targets, shape (N_tr,).
        x_te (np.ndarray): Standardized test features, shape (N_te, D).
        n_feat (int): Number of random cosine features.
        lam (float): L2 ridge penalty.
        seed (int): Fixed RNG seed.

    Returns:
        np.ndarray: Predictions, shape (N_te,).
    """
    rng = np.random.default_rng(seed)
    d = x_tr.shape[1]
    scale = 1.0 / np.sqrt(float(d))
    w = rng.normal(0.0, scale, size=(d, n_feat)).astype(np.float32)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_feat)).astype(np.float32)

    def feat(x):
        z = np.cos(x @ w + b) * np.sqrt(2.0 / n_feat)
        return np.hstack([z, np.ones((len(x), 1), dtype=np.float32)]).astype(np.float64)

    z_tr = feat(x_tr)
    a = z_tr.T @ z_tr
    a[np.arange(n_feat), np.arange(n_feat)] += lam
    coef = np.linalg.solve(a, z_tr.T @ y_tr)
    return feat(x_te) @ coef


def cross_demo_1nn_disagreement(x_full, y_log, demo_id, batch=1024):
    """Compute |log(h_i / h_nn)| against the closest state in any other demo.

    Args:
        x_full (np.ndarray): Standardized full-state features across all demos, shape (M, D).
        y_log (np.ndarray): Log-duration targets, shape (M,).
        demo_id (np.ndarray): Demo index per sample, shape (M,).
        batch (int): Query batch size.

    Returns:
        np.ndarray: Absolute log-ratio disagreement per sample, shape (M,).
    """
    norms = np.sum(x_full * x_full, axis=1)
    out = np.empty(len(x_full), dtype=np.float64)
    for start in range(0, len(x_full), batch):
        end = min(len(x_full), start + batch)
        q = x_full[start:end]
        d2 = np.maximum(0.0, np.sum(q * q, axis=1, keepdims=True) + norms[None, :] - 2.0 * (q @ x_full.T))
        same = demo_id[start:end, None] == demo_id[None, :]
        d2[same] = np.inf
        nn = np.argmin(d2, axis=1)
        out[start:end] = np.abs(y_log[start:end] - y_log[nn])
    return out


def eval_cv(samples, target_key, mask=None, n_folds=5):
    """Run 5-fold cross-validation by demo for kin-kNN, full-kNN, and full-RFF-Ridge.

    Args:
        samples (dict): Output of build_samples.
        target_key (str): Key of log-duration target ("y_h0", "y_t3", or "y_t10").
        mask (np.ndarray | None): Optional boolean subset mask.
        n_folds (int): Number of demo folds.

    Returns:
        dict: Probe name -> dict with r2, med_rel_pct, p90_rel_pct, y_true, y_pred, demo_mae.
    """
    if mask is None:
        mask = np.ones(len(samples["demo_id"]), dtype=bool)
    demo_id = samples["demo_id"][mask]
    x_kin = samples["x_kin"][mask]
    x_full = samples["x_full"][mask]
    y = samples[target_key][mask]

    preds = {p: np.full(len(y), np.nan, dtype=np.float64) for p in ("kin-kNN", "full-kNN", "full-RFF")}
    for fold in range(n_folds):
        te = (demo_id % n_folds) == fold
        tr = ~te
        assert len(set(demo_id[tr].tolist()) & set(demo_id[te].tolist())) == 0
        xk_tr, xk_te = standardize(x_kin[tr], x_kin[te])
        xf_tr, xf_te = standardize(x_full[tr], x_full[te])
        preds["kin-kNN"][te] = predict_knn_tree(xk_tr, y[tr], xk_te, k=25)
        preds["full-kNN"][te] = predict_knn_dense(xf_tr, y[tr], xf_te, k=25)
        preds["full-RFF"][te] = predict_rff_ridge(xf_tr, y[tr], xf_te, n_feat=1500, lam=10.0, seed=0)

    out = {}
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    for name, yh in preds.items():
        assert np.all(np.isfinite(yh))
        r2 = 1.0 - float(np.sum((y - yh) ** 2)) / ss_tot
        rel = 100.0 * np.abs(np.exp(yh) - np.exp(y)) / np.exp(y)
        abs_log = np.abs(yh - y)
        demo_mae = np.array([abs_log[demo_id == d].mean() for d in range(200)], dtype=np.float64)
        out[name] = {
            "r2": r2,
            "med_rel_pct": float(np.median(rel)),
            "p90_rel_pct": float(np.percentile(rel, 90)),
            "y_true": y,
            "y_pred": yh,
            "demo_mae": demo_mae,
        }

    # Model-free cross-demo 1-NN disagreement in standardized full-state space.
    xf_all, _ = standardize(x_full, x_full[:1])
    dis = cross_demo_1nn_disagreement(xf_all, y, demo_id)
    dis_pct = 100.0 * (np.exp(dis) - 1.0)
    out["1NN-disagree"] = {
        "med_pct": float(np.median(dis_pct)),
        "p90_pct": float(np.percentile(dis_pct, 90)),
        "demo_med_log": np.array([np.median(dis[demo_id == d]) for d in range(200)], dtype=np.float64),
    }
    return out


def plot_metrics(results, out_path):
    """Plot 5-fold CV R^2 and median relative error for h_0 and T_3 across methods and probes.

    Args:
        results (dict): Method label -> target key -> probe results.
        out_path (Path): Output PNG path.

    Returns:
        None: Writes the plot file.
    """
    methods = list(results.keys())
    probes = ("kin-kNN", "full-kNN", "full-RFF")
    colors = ("#4c78a8", "#f58518", "#54a24b")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    x = np.arange(len(methods))
    w = 0.25

    for col, (tkey, tlbl) in enumerate([("y_h0", "Next segment duration h_0"), ("y_t3", "3-segment horizon T_3")]):
        ax = axes[0, col]
        for idx, (probe, color) in enumerate(zip(probes, colors)):
            vals = [results[m][tkey][probe]["r2"] for m in methods]
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=color, label=probe)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15)
        ax.set_ylim(min(-0.08, ax.get_ylim()[0]), 1.0)
        ax.set_ylabel("5-fold CV R^2 (log scale)")
        ax.set_title(f"{tlbl}: Variance explained (R^2, higher is better)")
        ax.grid(True, axis="y", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=8.5)

        ax = axes[1, col]
        for idx, (probe, color) in enumerate(zip(probes, colors)):
            vals = [results[m][tkey][probe]["med_rel_pct"] for m in methods]
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=color, label=probe)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15)
        ax.set_ylabel("Median relative error (%)")
        ax.set_title(f"{tlbl}: Held-out median relative error (lower is better)")
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Experiment 2A: Causal timing target predictability on 200 Tool Hang PH demos (5-fold demo CV)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_scatter(results, out_path):
    """Plot held-out predicted vs. true h_0 (full-RFF) for S-fit, E-fit, BSP-9D, and BSP-10D.

    Args:
        results (dict): Method label -> target key -> probe results.
        out_path (Path): Output PNG path.

    Returns:
        None: Writes the plot file.
    """
    show = list(results)
    fig, axes = plt.subplots(1, len(show), figsize=(14.5, 3.8), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for ax, label in zip(axes, show):
        r = results[label]["y_h0"]["full-RFF"]
        yt = np.exp(r["y_true"])
        yp = np.exp(r["y_pred"])
        # Subsample up to 4,000 points for readable scatter density.
        if len(yt) > 4000:
            idx = rng.choice(len(yt), size=4000, replace=False)
            yt, yp = yt[idx], yp[idx]
        ax.scatter(yt, yp, s=5, alpha=0.22, edgecolors="none", color="#1f77b4")
        ax.plot([0.05, 1.5], [0.05, 1.5], "r--", linewidth=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.04, 1.6)
        ax.set_ylim(0.04, 1.6)
        ax.set_title(f"{label}\nR^2 = {r['r2']:.3f}, med err = {r['med_rel_pct']:.1f}%", fontsize=9.5)
        ax.set_xlabel("True h_0 (s)")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("Predicted h_0 (s, full-RFF 5-fold CV)")
    fig.suptitle("Held-out predicted vs. true segment duration h_0", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    """Run Experiment 2A predictability benchmarks and save tables and plots.

    Args:
        None: Arguments come from the command line.

    Returns:
        None: Nothing.
    """
    root = Path("data/robomimic/datasets/tool_hang/ph")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "low_dim_v15.hdf5")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--c", type=float, default=1.5, help="Clock constant of S-fit (E-fit gets the same K)")
    parser.add_argument("--h-min", type=float, default=0.10, help="Shortest segment of S-fit and E-fit, s")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/tool_hang/exp2a_predictability"))
    args = parser.parse_args()

    obs_map = load_observations(args.source)
    demos = sorted(obs_map.keys(), key=lambda k: int(k.split("_")[1]))
    w_all = np.concatenate([obs_map[d]["w_mag"][1:] for d in demos])
    v_all = np.concatenate([obs_map[d]["v_mag"][1:] for d in demos])
    print(f"Loaded {len(demos)} demos | obs |v| med {np.median(v_all):.3f} m/s, |w| med {np.median(w_all):.3f} rad/s (p99 {np.percentile(w_all, 99):.2f})")

    h_methods = load_method_durations(root, demos, args.workers, args.c, args.h_min)
    results = {}
    for label, h_map in h_methods.items():
        samples = build_samples(obs_map, h_map, demos)
        print(f"Evaluating {label} ({len(samples['y_h0'])} knots, {int(samples['has_t10'].sum())} T_10 knots)...", flush=True)
        results[label] = {
            "n_knots": int(len(samples["y_h0"])),
            "y_h0": eval_cv(samples, "y_h0"),
            "y_t3": eval_cv(samples, "y_t3"),
            "y_t10": eval_cv(samples, "y_t10", mask=samples["has_t10"]),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_metrics(results, args.out_dir / "exp2a_metrics.png")
    plot_scatter(results, args.out_dir / "exp2a_scatter.png")

    lines = ["# Experiment 2A: Causal Timing Predictability (5-fold demo CV, 200 demos)", ""]
    ref = results[s_label(args.c)]
    for tkey, tlbl in [("y_h0", "Next segment duration `h_0`"), ("y_t3", "3-segment horizon `T_3`"), ("y_t10", "10-segment horizon `T_10`")]:
        lines += [
            f"## {tlbl}",
            "",
            "| Method | knots | kin-kNN R² | full-kNN R² | full-RFF R² | full-RFF med / p90 err | 1-NN cross-demo med / p90 | p vs S-fit (full-RFF) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, r in results.items():
            tr = r[tkey]
            p_str = "—"
            if label != s_label(args.c):
                diff = tr["full-RFF"]["demo_mae"] - ref[tkey]["full-RFF"]["demo_mae"]
                p_val = float(wilcoxon(diff[diff != 0]).pvalue)
                p_str = f"{p_val:.2e}"
            lines.append(
                f"| {label} | {r['n_knots']} | {tr['kin-kNN']['r2']:.3f} | {tr['full-kNN']['r2']:.3f} | "
                f"{tr['full-RFF']['r2']:.3f} | {tr['full-RFF']['med_rel_pct']:.1f}% / {tr['full-RFF']['p90_rel_pct']:.1f}% | "
                f"{tr['1NN-disagree']['med_pct']:.1f}% / {tr['1NN-disagree']['p90_pct']:.1f}% | {p_str} |"
            )
        lines.append("")

    md = "\n".join(lines)
    (args.out_dir / "exp2a_summary.md").write_text(md)
    print("\n" + md)

    serial = {
        label: {
            "n_knots": r["n_knots"],
            **{
                tkey: {
                    p: {k: v for k, v in pv.items() if isinstance(v, (int, float))}
                    for p, pv in r[tkey].items()
                }
                for tkey in ("y_h0", "y_t3", "y_t10")
            },
        }
        for label, r in results.items()
    }
    (args.out_dir / "exp2a_summary.json").write_text(json.dumps(serial, indent=1))
    print(f"Wrote summary and plots to {args.out_dir}")


if __name__ == "__main__":
    main()
