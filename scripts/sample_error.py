"""H52 diagnostic: error of sampled action chunks against the demo chunks, in mm and degrees, for RFM or DDPM runs.

Run from the repo root:
    uv run python scripts/sample_error.py --run checkpoints/h50 --step 1900000
    uv run python scripts/sample_error.py --run checkpoints/dp-t --step 1900000 --ddpm --ddim-steps 10
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from flax import nnx
from scipy.spatial.transform import Rotation

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.datasets import window_loader as wl
from bezier_rfm.diffusion import ddpm
from bezier_rfm.flow_matching import chunk
from bezier_rfm.models.chunk_transformer import ChunkTransformer
from bezier_rfm.training import load_params

# ChunkExecutor executes chunk steps 1..8.
EXEC = slice(1, 9)


def errors(pred, true):
    """Compute per-step pose and gripper errors of predicted actions.

    Args:
        pred (np.ndarray): Predicted actions [pos, rotvec, grip], shape (n, T_P, 7).
        true (np.ndarray): Demo actions, shape (n, T_P, 7).

    Returns:
        tuple: Position error in mm, rotation error in degrees, gripper sign error, each shape (n, T_P).
    """
    pos = 1e3 * np.linalg.norm(pred[..., :3] - true[..., :3], axis=-1)
    rp = Rotation.from_rotvec(pred[..., 3:6].reshape(-1, 3))
    rt = Rotation.from_rotvec(true[..., 3:6].reshape(-1, 3))
    rot = np.degrees((rp.inv() * rt).magnitude()).reshape(pos.shape)
    grip = (np.sign(pred[..., 6]) != np.sign(true[..., 6])).astype(float)
    return pos, rot, grip


def spread(pred, draws):
    """Compute the mean pairwise distance between draws of the same chunk.

    Args:
        pred (np.ndarray): Predicted actions, draws of one chunk in consecutive rows, shape (n * draws, T_P, 7).
        draws (int): Draws per chunk.

    Returns:
        tuple: Position spread in mm, rotation spread in degrees, gripper sign disagreement, each shape (n, T_P).
    """
    p = pred.reshape((-1, draws) + pred.shape[1:])
    pairs = [(a, b) for a in range(draws) for b in range(a + 1, draws)]
    out = [errors(p[:, a], p[:, b]) for a, b in pairs]
    return tuple(np.mean([o[k] for o in out], 0) for k in range(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=1900000)
    ap.add_argument("--ddpm", action="store_true", help="--run is a DDPM run (H51)")
    ap.add_argument("--ddim-steps", type=int, help="DDIM steps (DDPM runs; default: DDPM over all K steps)")
    ap.add_argument("--nfe", type=int, help="sampler steps (RFM runs; default: the run config)")
    ap.add_argument("--n", type=int, default=1024, help="chunks per set")
    ap.add_argument("--draws", type=int, default=4, help="samples per chunk")
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args()
    run_dir = Path(args.run)
    cfg = json.loads((run_dir / "config.json").read_text())

    demos = cl.load_demos(cfg["data"])
    stats, val = wl.load_stats(run_dir / "stats.json", cls=chunk.ChunkStats)
    ch = cl.make_chunks(demos, stats)
    is_val = np.isin(ch["demo"], val)
    true_all = chunk.to_actions(chunk.ChunkState(ch["pos"], ch["rot"], ch["grip"]), stats)

    if args.ddpm:
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), tok_out=10, dropout=cfg["dropout"], time_emb="dp")
        sched = ddpm.make_schedule(cfg["num_train_timesteps"])
        run = jax.jit(lambda m, obs, key: ddpm.sample(m, sched, key, obs, args.ddim_steps))
        decode = lambda x: ddpm.to_actions(x, stats)
        sampler = f"ddim{args.ddim_steps}" if args.ddim_steps else f"ddpm{cfg['num_train_timesteps']}"
    else:
        model = ChunkTransformer(nnx.Rngs(params=0, dropout=0), dropout=cfg["dropout"])
        nfe = args.nfe or cfg["nfe"]
        run = jax.jit(lambda m, obs, key: chunk.sample(m, chunk.sample_prior(key, obs.shape[0]), obs, nfe))
        decode = lambda x: chunk.to_actions(x, stats)
        sampler = f"nfe{nfe}"
    load_params(model, run_dir / f"ema_{args.step:07d}.pkl")
    model.eval()

    rng = np.random.default_rng(0)
    key = jax.random.PRNGKey(0)
    out = {"run": str(run_dir), "step": args.step, "sampler": sampler}
    for name, mask in (("val", is_val), ("train", ~is_val)):
        # The same chunks for every run: the choice depends only on the split and the seed.
        rows = np.repeat(rng.choice(np.flatnonzero(mask), args.n, replace=mask.sum() < args.n), args.draws)
        pred = []
        for b in range(0, len(rows), args.batch):
            key, sub = jax.random.split(key)
            pred.append(decode(jax.device_get(run(model, ch["obs"][rows[b:b + args.batch]], sub))))
        pred = np.concatenate(pred)
        pos, rot, grip = (e[:, EXEC] for e in errors(pred, true_all[rows]))
        s_pos, s_rot, s_grip = (e[:, EXEC] for e in spread(pred, args.draws))
        out[name] = {"pos_mm_mean": float(pos.mean()), "pos_mm_median": float(np.median(pos)),
                     "rot_deg_mean": float(rot.mean()), "rot_deg_median": float(np.median(rot)),
                     "grip_err": float(grip.mean()),
                     "pos_mm_by_step": pos.mean(0).round(2).tolist(), "rot_deg_by_step": rot.mean(0).round(3).tolist(),
                     "spread_pos_mm_mean": float(s_pos.mean()), "spread_rot_deg_mean": float(s_rot.mean()),
                     "spread_grip": float(s_grip.mean()),
                     "spread_pos_mm_p90_p99": np.percentile(s_pos.mean(1), [90, 99]).round(2).tolist(),
                     "spread_rot_deg_p90_p99": np.percentile(s_rot.mean(1), [90, 99]).round(3).tolist(),
                     "spread_pos_mm_by_step": s_pos.mean(0).round(2).tolist(),
                     "spread_rot_deg_by_step": s_rot.mean(0).round(3).tolist()}
        o = out[name]
        print(f"{name}: pos {o['pos_mm_mean']:.2f} mm (median {o['pos_mm_median']:.2f}), "
              f"rot {o['rot_deg_mean']:.3f} deg (median {o['rot_deg_median']:.3f}), grip sign err {o['grip_err']:.4f}")
        print(f"  spread between draws: pos {o['spread_pos_mm_mean']:.2f} mm (chunk p90/p99 {o['spread_pos_mm_p90_p99']}), "
              f"rot {o['spread_rot_deg_mean']:.3f} deg (p90/p99 {o['spread_rot_deg_p90_p99']}), grip {o['spread_grip']:.4f}")
    path = Path("docs/tool_hang/h52") / f"sample_error_{run_dir.name}_{args.step}_{sampler}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
