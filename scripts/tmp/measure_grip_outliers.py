"""Measure gripper-token outliers in local window fits and write a JSON summary.

Usage:
    uv run python scripts/tmp/measure_grip_outliers.py --fits-dir <dir> [<dir> ...] --out grip_outliers.json
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

QUANTILES = [50, 90, 99, 99.9, 99.99, 100]
THRESHOLDS = [1, 2, 5, 10, 100, 1e3, 1e6]


def _attrs(f):
    """Return the HDF5 file attributes as JSON-safe values."""
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else v) for k, v in f.attrs.items()}


def measure(fits_dir, top):
    """Summarize |grip| over the valid tokens of every demo file in one fits directory.

    Args:
        fits_dir (Path): Directory of demo_<i>.hdf5 window fits.
        top (int): Number of worst windows to list.

    Returns:
        dict: Token quantiles, window counts above thresholds, squared-error shares, per-demo and worst-window lists.
    """
    files = sorted(fits_dir.glob("demo_*.hdf5"), key=lambda p: int(p.stem.split("_")[1]))
    demo, t, wmax, wtok, wsq, tokens, per_demo, attrs = [], [], [], [], [], [], {}, None
    for p in files:
        d = int(p.stem.split("_")[1])
        with h5py.File(p, "r") as f:
            g = np.abs(f["grip"][()].astype(np.float64))
            valid = f["valid_mask"][()] if "valid_mask" in f else np.ones_like(g, bool)
            attrs = attrs or _attrs(f)
        g = np.where(valid, g, 0.0)
        tokens.append(g[valid])
        demo.append(np.full(len(g), d))
        t.append(np.arange(len(g)))
        wmax.append(g.max(1))
        wtok.append(g.argmax(1))
        wsq.append((g ** 2).sum(1))
        per_demo[d] = {"n_windows": len(g), "max_abs": float(g.max()), "n_windows_gt2": int((g.max(1) > 2).sum())}
    demo, t, wmax, wtok, wsq, tokens = map(np.concatenate, (demo, t, wmax, wtok, wsq, tokens))
    order = np.argsort(-wmax)
    sq_sorted = np.sort(wsq)[::-1]
    total_sq = float(wsq.sum())
    bad = {d: v for d, v in per_demo.items() if v["n_windows_gt2"] > 0}
    return {
        "fits_dir": str(fits_dir),
        "file_attrs": attrs,
        "n_demos": len(files),
        "n_windows": int(len(wmax)),
        "n_valid_tokens": int(len(tokens)),
        "token_abs_quantiles": {str(q): float(np.percentile(tokens, q)) for q in QUANTILES},
        "windows_max_abs_gt": {str(th): int((wmax > th).sum()) for th in THRESHOLDS},
        "demos_with_window_gt2": len(bad),
        "sum_sq_total": total_sq,
        # Share of sum(g^2) carried by the worst windows: near 1 means a few windows set the grip loss scale.
        "sum_sq_share_top": {str(k): float(sq_sorted[:k].sum() / total_sq) for k in (1, 10, 100)},
        "mean_sq_without_gt2_windows": float(wsq[wmax <= 2].sum() / max(1, (wmax <= 2).sum())),
        "worst_windows": [{"demo": int(demo[i]), "t": int(t[i]), "max_abs": float(wmax[i]), "token": int(wtok[i])} for i in order[:top]],
        "per_demo_bad": {str(d): v for d, v in sorted(bad.items(), key=lambda kv: -kv[1]["max_abs"])},
    }


def main():
    """Measure each fits directory and write one JSON file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits-dir", nargs="+", required=True)
    ap.add_argument("--out", default="grip_outliers.json")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()
    res = [measure(Path(d), args.top) for d in args.fits_dir]
    Path(args.out).write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["fits_dir"], "windows", r["n_windows"], "max", r["token_abs_quantiles"]["100"], "gt2", r["windows_max_abs_gt"]["2"],
              "top10 share", round(r["sum_sq_share_top"]["10"], 4))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
