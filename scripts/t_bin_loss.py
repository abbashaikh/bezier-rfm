"""H50 diagnostic: flow-matching loss and time sensitivity of a chunk RFM checkpoint, per flow-time bin.

Run from the repo root:
    uv run python scripts/t_bin_loss.py --run checkpoints/h50 --step 1900000
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.flow_matching import chunk
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params


@jax.jit
def _bin_stats(model, x0, x1, t, obs, dt):
    xt, u = chunk.geodesic(x0, x1, t)
    tok = chunk.encode(xt)
    v = model(tok, obs, t)
    se = (v - u) ** 2
    # Same x_t, flow time moved by dt: how much the prediction changes with t alone.
    dv = (model(tok, obs, t + dt) - v) ** 2
    terms = lambda a: jnp.stack([a[..., :3].mean((1, 2)), a[..., 3:6].mean((1, 2)), a[..., 6].mean(1)], -1)
    return terms(se), terms(dv), terms(v ** 2)


def per_bin(model, x1_all, obs_all, rows, n_bins, dt, seed):
    """Compute term MSE, t-sensitivity and velocity power in each flow-time bin.

    Args:
        model (nnx.Module): EMA model in eval mode.
        x1_all (chunk.ChunkState): Device targets of all chunks.
        obs_all (jnp.ndarray): Observations of all chunks, shape (N, 2, 53).
        rows (np.ndarray): Chunk indices of the probe, shape (n,).
        n_bins (int): Number of equal bins of [0, 1].
        dt (float): Flow-time shift of the sensitivity check.
        seed (int): Seed of the prior and in-bin times.

    Returns:
        tuple: MSE, sensitivity and power, each shape (n_bins, 3) in TERMS order.
    """
    n = len(rows)
    rng = np.random.default_rng(seed)
    x0 = chunk.sample_prior(jax.random.PRNGKey(seed), n)
    x1, obs = wl.take(x1_all, jnp.asarray(rows)), obs_all[rows]
    out = []
    for b in range(n_bins):
        # The same chunks and prior draws in every bin, so bins differ only in t.
        t = jnp.asarray((b + rng.random(n)) / n_bins * (1 - dt), jnp.float32)
        out.append([np.asarray(a).mean(0) for a in _bin_stats(model, x0, x1, t, obs, dt)])
    return tuple(np.stack(a) for a in zip(*out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="checkpoints/h50")
    ap.add_argument("--step", type=int, default=1900000)
    ap.add_argument("--n", type=int, default=2048, help="probe chunks per set")
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--out", default="docs/tool_hang/h50/t_bin_loss.png")
    args = ap.parse_args()
    run_dir = Path(args.run)
    cfg = json.loads((run_dir / "config.json").read_text())

    demos = cl.load_demos(cfg["data"])
    stats, val = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    ch = cl.make_chunks(demos, stats)
    is_val = np.isin(ch["demo"], val)
    x1_all, obs_all = jax.device_put((chunk.ChunkState(ch["pos"], ch["rot"], ch["grip"]), ch["obs"]))

    model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
    load_params(model, run_dir / f"ema_{args.step}.pkl")
    model.eval()

    rng = np.random.default_rng(0)
    res = {}
    for name, mask, seed in (("val", is_val, 1), ("train", ~is_val, 2)):
        rows = rng.choice(np.flatnonzero(mask), args.n, replace=mask.sum() < args.n)
        res[name] = per_bin(model, x1_all, obs_all, rows, args.bins, args.dt, seed)

    centers = (np.arange(args.bins) + 0.5) / args.bins * (1 - args.dt)
    print("t_center | val pos rot grip | train pos rot grip | val-train total | sens(dt) pos rot grip | |v|^2 pos rot grip")
    for b, tc in enumerate(centers):
        mv, mt, sv, pv = res["val"][0][b], res["train"][0][b], res["val"][1][b], res["val"][2][b]
        print(f"{tc:.3f} | {mv[0]:.4f} {mv[1]:.4f} {mv[2]:.4f} | {mt[0]:.4f} {mt[1]:.4f} {mt[2]:.4f} | "
              f"{(mv - mt) @ chunk.WEIGHTS:+.4f} | {sv[0]:.2e} {sv[1]:.2e} {sv[2]:.2e} | {pv[0]:.3f} {pv[1]:.3f} {pv[2]:.3f}")
    for name in res:
        print(f"{name} mean weighted loss {(res[name][0] @ chunk.WEIGHTS).mean():.4f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, term in enumerate(chunk.TERMS):
        ax[0].plot(centers, res["val"][0][:, i], "-o", ms=3, label=f"val {term}")
        ax[0].plot(centers, res["train"][0][:, i], "--", c=ax[0].lines[-1].get_color(), label=f"train {term}")
        ax[2].semilogy(centers, res["val"][1][:, i] / res["val"][2][:, i], "-o", ms=3, label=term)
    ax[0].set(xlabel="flow time t", ylabel="MSE per component", yscale="log", title=f"FM loss per t bin (step {args.step})")
    ax[0].legend(fontsize=7, ncol=3)
    gap = (res["val"][0] - res["train"][0]) @ chunk.WEIGHTS
    ax[1].bar(centers, gap, width=0.8 / args.bins)
    ax[1].axhline(0, c="gray", lw=0.5)
    ax[1].set(xlabel="flow time t", ylabel="weighted loss, val - train", title="Generalization gap per t bin")
    ax[2].set(xlabel="flow time t", ylabel=f"|v(t+{args.dt}) - v(t)|² / |v(t)|²", title="Sensitivity of the prediction to t (val)")
    ax[2].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print("saved", args.out)


if __name__ == "__main__":
    main()
