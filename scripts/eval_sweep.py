"""Evaluate EMA checkpoints of several training seeds and report Best / Last-10 success (DP protocol).

Run from the repo root:
    uv run python scripts/eval_sweep.py --runs checkpoints/h47 checkpoints/h47_s1 checkpoints/h47_s2           # last 10
    uv run python scripts/eval_sweep.py --runs checkpoints/h47 checkpoints/h47_s1 checkpoints/h47_s2 --all     # every checkpoint
    uv run python scripts/eval_sweep.py --runs checkpoints/h47 checkpoints/h47_s1 checkpoints/h47_s2 --report-only
Each checkpoint is evaluated by eval_joint.py on the same test env seeds; results already in <run>/eval_joint.jsonl are reused.
Best = per-seed max over the evaluated checkpoints; Last-10 = per-seed mean over the last 10 saved checkpoints; both averaged over seeds.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


def saved_steps(run_dir):
    """List the EMA checkpoint steps of a run in increasing order.

    Args:
        run_dir (Path): Run directory.

    Returns:
        list: Checkpoint steps (int).
    """
    return sorted(int(re.findall(r"\d+", p.name)[0]) for p in run_dir.glob("ema_*.pkl"))


def load_results(run_dir, tag):
    """Read the test success of each evaluated step whose eval settings match tag.

    Args:
        run_dir (Path): Run directory.
        tag (dict): Eval settings (nfe, m, n_test, seed) a result must match.

    Returns:
        dict: Step (int) -> test success rate (float).
    """
    path = run_dir / "eval_joint.jsonl"
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        r = json.loads(line)
        if all(r.get(k) == v for k, v in tag.items()):
            out[r["step"]] = r["rollout/success_test"]
    return out


def summarize(runs, tag, last):
    """Compute per-seed and seed-averaged Best / Last-N success.

    Args:
        runs (list): Run directories (Path), one per training seed.
        tag (dict): Eval settings a result must match.
        last (int): Number of final saved checkpoints in Last-N.

    Returns:
        dict: Per-run rows and the seed mean / std of Best and Last-N.
    """
    rows = []
    for run in runs:
        res = load_results(run, tag)
        tail = saved_steps(run)[-last:]
        missing = [s for s in tail if s not in res]
        rows.append({"run": str(run), "n_evaluated": len(res), "best": max(res.values(), default=float("nan")),
                     "best_step": max(res, key=res.get, default=None),
                     "last": float(np.mean([res[s] for s in tail])) if tail and not missing else float("nan"),
                     "missing_last": missing})
    best, lastn = np.array([r["best"] for r in rows]), np.array([r["last"] for r in rows])
    return {"rows": rows, "best_mean": float(best.mean()), "best_std": float(best.std()),
            "last_mean": float(lastn.mean()), "last_std": float(lastn.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories, one per training seed")
    ap.add_argument("--last", type=int, default=10, help="final checkpoints in Last-N")
    ap.add_argument("--all", action="store_true", help="evaluate every saved checkpoint (needed for a fair Best)")
    ap.add_argument("--report-only", action="store_true", help="skip rollouts; summarize existing results")
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="policy sampling seed, the same for every checkpoint")
    ap.add_argument("--n-envs", type=int, default=10)
    args = ap.parse_args()
    tag = {"nfe": args.nfe, "m": args.m, "n_test": args.n_test, "seed": args.seed}

    if not args.report_only:
        script = Path(__file__).with_name("eval_joint.py")
        for run in args.runs:
            steps = saved_steps(run)
            # Evaluate the Last-N tail first so the cheaper number is ready early.
            order = steps[-args.last:] + (steps[:-args.last] if args.all else [])
            for step in order:
                # eval_joint.py skips a step that already has a result with the same settings.
                subprocess.run([sys.executable, str(script), "--run", str(run), "--step", str(step),
                                "--nfe", str(args.nfe), "--m", str(args.m), "--n-test", str(args.n_test),
                                "--seed", str(args.seed), "--n-envs", str(args.n_envs), "--wandb", "disabled"],
                               check=True)

    s = summarize(args.runs, tag, args.last)
    for r in s["rows"]:
        note = f" (missing last-{args.last} steps: {r['missing_last']})" if r["missing_last"] else ""
        print(f"{r['run']}: best {r['best']:.3f} at step {r['best_step']} over {r['n_evaluated']} checkpoints, "
              f"last-{args.last} {r['last']:.3f}{note}")
    print(f"mean over {len(s['rows'])} seeds: best {s['best_mean']:.3f} ± {s['best_std']:.3f}, "
          f"last-{args.last} {s['last_mean']:.3f} ± {s['last_std']:.3f}")


if __name__ == "__main__":
    main()
