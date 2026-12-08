"""H53: chunk-to-chunk consistency in closed-loop rollouts saved by failure_analysis.py (--chunk or --ddpm).

Run from the repo root:
    uv run python scripts/boundary_jumps.py docs/tool_hang/h53/h50_nfe10_1900000.npz docs/tool_hang/h53/dpt_ddim10_1900000.npz
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sample_error import errors

STAGES = ("start", "frame grasped", "frame assembled", "tool grasped", "tool hung")


def boundaries(d):
    """Collect one row per chunk boundary of all episodes in one file.

    Args:
        d (np.lib.npyio.NpzFile): Episodes from failure_analysis.py with chunks.

    Returns:
        dict: Arrays per boundary: overlap pos (mm) and rot (deg) disagreement at the executed and next step,
            grip sign flip, executed-command jump and median in-chunk step (mm), stage, success, kind.
    """
    rows = {k: [] for k in ("pos0", "rot0", "pos1", "rot1", "grip1", "jump", "step", "stage", "success", "test")}
    for i in range(len(d["start"])):
        ch, cs, act, ph = d[f"{i}/chunks"], d[f"{i}/call_steps"], d[f"{i}/actions"], d[f"{i}/phases"]
        stage = np.cumprod(np.logical_or.accumulate(ph, axis=0), axis=1).sum(axis=1)
        inner = 1e3 * np.linalg.norm(np.diff(act[:, :3], axis=0), axis=-1)
        for c in range(1, len(ch)):
            s = cs[c]
            if s >= len(act):
                continue
            # New chunk step 0 and the old chunk step 8 are the same (already executed) step; new step 1 and old step 9 the next one.
            p0, r0, _ = errors(ch[c][None, 0:1], ch[c - 1][None, 8:9])
            p1, r1, g1 = errors(ch[c][None, 1:2], ch[c - 1][None, 9:10])
            rows["pos0"].append(p0.item()); rows["rot0"].append(r0.item())
            rows["pos1"].append(p1.item()); rows["rot1"].append(r1.item()); rows["grip1"].append(g1.item())
            rows["jump"].append(inner[s - 1])
            rows["step"].append(np.median(inner[max(s - 8, 0):s - 1]))
            rows["stage"].append(stage[s - 1])
            rows["success"].append(bool(d["success"][i]))
            rows["test"].append(d["kind"][i] == "test")
    return {k: np.array(v) for k, v in rows.items()}


def describe(b):
    """Summarize the boundary rows of one method.

    Args:
        b (dict): Boundary arrays from boundaries().

    Returns:
        dict: Mean and tail values overall, by outcome and by stage.
    """
    q = lambda a: {"mean": float(a.mean()), "p50": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                   "p99": float(np.percentile(a, 99)), "max": float(a.max())}
    out = {"n": int(len(b["pos1"])), "pos1_mm": q(b["pos1"]), "rot1_deg": q(b["rot1"]), "pos0_mm": q(b["pos0"]),
           "rot0_deg": q(b["rot0"]), "grip_flip": float(b["grip1"].mean()),
           "jump_over_step": q(b["jump"] / np.maximum(b["step"], 1e-3)),
           "frac_pos1_gt_10mm": float((b["pos1"] > 10).mean()), "frac_pos1_gt_20mm": float((b["pos1"] > 20).mean())}
    for name, m in (("success_eps", b["success"]), ("failed_eps", ~b["success"])):
        out[name] = {"n": int(m.sum()), "pos1_mm_mean": float(b["pos1"][m].mean()) if m.any() else None,
                     "pos1_mm_p90": float(np.percentile(b["pos1"][m], 90)) if m.any() else None}
    out["by_stage_pos1_mm_mean"] = {STAGES[s]: float(b["pos1"][b["stage"] == s].mean()) for s in np.unique(b["stage"])}
    out["by_stage_n"] = {STAGES[s]: int((b["stage"] == s).sum()) for s in np.unique(b["stage"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path, nargs="+", help="episode files with chunks")
    ap.add_argument("--out", type=Path, default=Path("docs/tool_hang/h53/boundary_jumps"))
    args = ap.parse_args()
    res, rows = {}, {}
    for f in args.npz:
        d = np.load(f)
        rows[f.stem] = boundaries(d)
        res[f.stem] = describe(rows[f.stem])
        res[f.stem]["test_success"] = float(d["success"][d["kind"] == "test"].mean())
        r = res[f.stem]
        print(f"== {f.stem}: test success {r['test_success']:.2f}, {r['n']} boundaries")
        for k in ("pos1_mm", "rot1_deg", "pos0_mm", "rot0_deg", "jump_over_step"):
            print(f"  {k:15s} " + "  ".join(f"{a} {v:.3f}" for a, v in r[k].items()))
        print(f"  grip flip {r['grip_flip']:.4f}; pos1 > 10 mm {r['frac_pos1_gt_10mm']:.3f}, > 20 mm {r['frac_pos1_gt_20mm']:.3f}")
        print(f"  success eps {r['success_eps']}  failed eps {r['failed_eps']}")
        print(f"  by stage pos1 mean {json.dumps({k: round(v, 2) for k, v in r['by_stage_pos1_mm_mean'].items()})}")
        print(f"  by stage n {r['by_stage_n']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, b in rows.items():
        for a, key, unit in ((ax[0], "pos1", "mm"), (ax[1], "rot1", "deg")):
            x = np.sort(b[key])
            a.semilogx(x, 1 - np.arange(len(x)) / len(x), label=name)
            a.set(xlabel=f"new chunk step 1 vs old chunk step 9 ({unit})", ylabel="fraction of boundaries above x", yscale="log")
        st = np.unique(b["stage"])
        ax[2].plot([STAGES[s] for s in st], [b["pos1"][b["stage"] == s].mean() for s in st], "-o", label=name)
    ax[0].set_title("Position disagreement at chunk boundaries")
    ax[1].set_title("Rotation disagreement at chunk boundaries")
    ax[2].set(ylabel="mean position disagreement (mm)", title="By task stage")
    ax[2].tick_params(axis="x", rotation=20)
    for a in ax:
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.out.with_suffix(".png"), dpi=120)
    print("saved", args.out.with_suffix(".png"), args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
