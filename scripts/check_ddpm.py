"""H51: pre-training checks of the Euclidean DDPM DP-T (docs/tool_hang/ddpm_implementation_plan.md).

Run from the repo root (stage 1 needs the dev group: diffusers==0.11.1):
    uv run python scripts/check_ddpm.py               # all stages
    uv run python scripts/check_ddpm.py --stages 1    # one stage
The default ChunkTransformer path (H50) was checked bit-identical before and after the time_emb edit on CPU
(GPU outputs vary from run to run by up to 4e-4, also without the edit).
"""

import argparse
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.spatial.transform import Rotation

from bezier_rfm.datasets import chunk_loader as cl
from bezier_rfm.diffusion import ddpm
from bezier_rfm.flow_matching import chunk
from bezier_rfm.models.chunk_transformer import ChunkTransformer, dp_time_emb

K = 100
SHAPE = (256, 10, 10)
DATA = "data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5"


def _stand_in_eps(x, k, lib):
    # A fixed smooth function of (x, k) in place of a model, the same in NumPy/JAX and torch.
    return 1.5 * lib.sin(x + 0.03 * k)


def check_schedule():
    """Stage 1: compare the schedule and the DDPM and DDIM steps with diffusers 0.11.1 (DP-T settings).

    Returns:
        dict: Pass flag per check.
    """
    # diffusers 0.11.1 imports its Flax schedulers when JAX is present; they fail on current JAX.
    os.environ["USE_FLAX"] = "0"
    import diffusers
    import torch
    from diffusers import DDIMScheduler, DDPMScheduler

    cfg = dict(num_train_timesteps=K, beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon")
    ref = DDPMScheduler(variance_type="fixed_small", **cfg)
    sched = ddpm.make_schedule(K)
    e_beta = np.abs(sched.betas - ref.betas.numpy()).max()
    e_ab = np.abs(sched.alpha_bar - ref.alphas_cumprod.numpy()).max()
    e_var = max(abs(float(sched.post_var[k]) - float(ref._get_variance(k))) for k in range(K))
    print(f"diffusers {diffusers.__version__}: max err beta {e_beta:.1e}, alpha_bar {e_ab:.1e}, post_var {e_var:.1e}")
    print(f"  beta[0] {sched.betas[0]:.3e} beta[99] {sched.betas[-1]:.3f} alpha_bar[99] {sched.alpha_bar[-1]:.2e}")

    # One DDPM step: diffusers draws its noise from the generator, so z is drawn with the same seed.
    rng = np.random.default_rng(0)
    x, eps = (rng.standard_normal(SHAPE).astype(np.float32) for _ in range(2))
    e_step = {}
    for k in (99, 50, 1, 0):
        z = torch.randn(SHAPE, generator=torch.Generator().manual_seed(k))
        want = ref.step(torch.from_numpy(eps), k, torch.from_numpy(x),
                        generator=torch.Generator().manual_seed(k)).prev_sample.numpy()
        got = np.asarray(ddpm.ddpm_step(sched, jnp.asarray(eps), jnp.asarray(k), jnp.asarray(x), jnp.asarray(z.numpy())))
        e_step[k] = np.abs(got - want).max()
    print("DDPM one step, max err: " + ", ".join(f"k={k} {e:.1e}" for k, e in e_step.items()))

    # Full DDPM-100 trajectory with the stand-in model and shared per-step noise.
    want, got = torch.from_numpy(x), jnp.asarray(x)
    for k in range(K - 1, -1, -1):
        z = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1000 + k))
        want = ref.step(_stand_in_eps(want, k, torch), k, want,
                        generator=torch.Generator().manual_seed(1000 + k)).prev_sample
        got = ddpm.ddpm_step(sched, _stand_in_eps(got, k, jnp), jnp.asarray(k), got, jnp.asarray(z.numpy()))
    e_ddpm = np.abs(np.asarray(got) - want.numpy()).max()
    print(f"DDPM-100 trajectory, max err {e_ddpm:.1e}")

    # Full DDIM-10 trajectory on DP's DDIM settings.
    ref_ddim = DDIMScheduler(set_alpha_to_one=True, steps_offset=0, **cfg)
    ref_ddim.set_timesteps(10)
    grid = ddpm.ddim_timesteps(10, K)
    same_grid = np.array_equal(grid, ref_ddim.timesteps.numpy())
    want, got = torch.from_numpy(x), jnp.asarray(x)
    for i, k in enumerate(grid):
        k_prev = grid[i + 1] if i + 1 < len(grid) else k - K // 10
        want = ref_ddim.step(_stand_in_eps(want, int(k), torch), int(k), want).prev_sample
        got = ddpm.ddim_step(sched, _stand_in_eps(got, int(k), jnp), jnp.asarray(k), jnp.asarray(k_prev), got)
    e_ddim = np.abs(np.asarray(got) - want.numpy()).max()
    print(f"DDIM-10 grid {grid.tolist()} (diffusers equal: {same_grid}), trajectory max err {e_ddim:.1e}")

    return {"schedule": max(e_beta, e_ab, e_var) < 1e-6, "ddpm step": max(e_step.values()) < 1e-6,
            "ddpm-100 trajectory": e_ddpm < 1e-5, "ddim grid": same_grid, "ddim-10 trajectory": e_ddim < 1e-5}


def _so3_err(rot):
    # Per matrix: largest deviation of R R^T from I, and |det R - 1|.
    eye = np.abs(rot @ np.swapaxes(rot, -1, -2) - np.eye(3)).max((-1, -2))
    return eye, np.abs(np.linalg.det(rot.astype(np.float64)) - 1.0)


def check_rot6d_and_actions(n=100_000):
    """Stage 2: rot6d round trip, valid SO(3) from noisy rot6d, and to_actions on the demo chunks.

    Args:
        n (int): Number of Haar rotations and of noisy rot6d vectors per kind.

    Returns:
        dict: Pass flag per check.
    """
    rng = np.random.default_rng(0)
    haar = np.asarray(chunk.haar(jax.random.PRNGKey(0), (n,)))
    # Near-pi: random axes at angles pi - delta, delta from 1e-1 down to 0.
    delta = np.repeat(np.concatenate([np.logspace(-1, -7, 7), [0.0]]), 1250)
    axis = rng.standard_normal((len(delta), 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    near_pi = Rotation.from_rotvec(axis * (np.pi - delta)[:, None]).as_matrix().astype(np.float32)
    e_trip = {}
    for name, rot in (("Haar", haar), ("near-pi", near_pi)):
        back = np.asarray(ddpm.decode_rot6d(ddpm.encode_rot6d(jnp.asarray(rot))))
        e_trip[name] = np.abs(back - rot).max()
    print(f"stage 2: decode(encode(R)) max err: Haar ({n}) {e_trip['Haar']:.1e}, "
          f"near-pi ({len(delta)}) {e_trip['near-pi']:.1e}")

    true6 = np.asarray(ddpm.encode_rot6d(jnp.asarray(haar)))
    ok_noisy = True
    for name, r6 in (("N(0, I)", rng.standard_normal((n, 6))), ("true + 0.3 N(0, I)", true6 + 0.3 * rng.standard_normal((n, 6)))):
        r6 = r6.astype(np.float32)
        eye, det = _so3_err(np.asarray(ddpm.decode_rot6d(jnp.asarray(r6))))
        a1, a2 = r6[:, :3].astype(np.float64), r6[:, 3:].astype(np.float64)
        sin = np.linalg.norm(np.cross(a1, a2), axis=-1) / (np.linalg.norm(a1, axis=-1) * np.linalg.norm(a2, axis=-1))
        # DP's float32 Gram-Schmidt loses orthogonality when a1 and a2 are almost parallel; the limit applies
        # only for sin(a1, a2) >= 0.1, the near-parallel tail is reported.
        m = sin >= 0.1
        ok_noisy &= bool(eye[m].max() < 1e-5 and det[m].max() < 1e-5)
        tail = (f"max |R R^T - I| {eye[~m].max():.1e}, |det - 1| {det[~m].max():.1e}" if (~m).any() else "none")
        print(f"  noisy rot6d {name}: sin >= 0.1 ({m.sum()}): max |R R^T - I| {eye[m].max():.1e}, "
              f"|det - 1| {det[m].max():.1e}; sin < 0.1 ({(~m).sum()}, reported only): {tail}")

    # Oracle actions: the demo chunks through encode and to_actions give back the raw demo actions.
    demos = cl.load_demos(DATA)
    stats = cl.fit_stats(demos)
    ch = cl.make_chunks(demos[:3], stats)
    act = ddpm.to_actions(ddpm.encode(jnp.asarray(ch["pos"]), jnp.asarray(ch["rot"]), jnp.asarray(ch["grip"])), stats)
    raw = np.concatenate([d["actions"][cl.chunk_index(len(d["actions"]))[1]] for d in demos[:3]])
    a_pos = float(np.abs(act[..., :3] - raw[..., :3]).max())
    # The relative angle is 0 also for the antipodal rotation vector at pi.
    rel = Rotation.from_rotvec(act[..., 3:6].reshape(-1, 3)).inv() * Rotation.from_rotvec(raw[..., 3:6].reshape(-1, 3))
    a_rot = float(rel.magnitude().max())
    a_norm = float(np.linalg.norm(act[..., 3:6], axis=-1).max())
    a_grip = float(np.abs(act[..., 6] - raw[..., 6]).max())
    print(f"  to_actions on {len(raw)} chunks of demos 0-2: max err pos {a_pos * 1e3:.1e} mm, rot {a_rot:.1e} rad, "
          f"grip {a_grip:.1e}; max |rotvec| {a_norm:.6f}")

    return {"rot6d round trip": max(e_trip.values()) < 1e-6, "noisy rot6d in SO(3)": ok_noisy,
            "oracle actions": a_pos < 1e-6 and a_rot < 1e-5 and a_grip == 0.0 and a_norm <= np.pi + 1e-6}


def _torch_sinusoidal_pos_emb(x, dim):
    # Copy of DP-T's SinusoidalPosEmb.forward (diffusion_policy/model/diffusion/positional_embedding.py).
    import torch

    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim) * -emb)
    emb = x[:, None] * emb[None, :]
    return torch.cat((emb.sin(), emb.cos()), dim=-1)


def check_model(n=16):
    """Stage 3: DP time embedding, parameter count, causal and memory masks, and finite gradients in train mode.

    Args:
        n (int): Batch size.

    Returns:
        dict: Pass flag per check.
    """
    import torch

    k_all = np.arange(K)
    e_emb = np.abs(np.asarray(dp_time_emb(jnp.asarray(k_all, jnp.float32), 256))
                   - _torch_sinusoidal_pos_emb(torch.from_numpy(k_all), 256).numpy()).max()
    print(f"stage 3: dp_time_emb vs DP-T SinusoidalPosEmb (torch, long k = 0..99, dim 256): max err {e_emb:.1e}")

    count = lambda m: sum(a.size for a in jax.tree.leaves(nnx.state(m, nnx.Param)))
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=1), tok_out=10, time_emb="dp")
    # Hand count of DP-T (Tool Hang low-dim: 10-D action in and out, 53-D obs, 8 layers, width 256), from H50.
    layer = 2 * (4 * (256 * 256 + 256)) + 3 * 512 + (256 * 1024 + 1024) + (1024 * 256 + 256)
    dpt_hand = 8 * layer + (10 * 256 + 256) + 10 * 256 + (53 * 256 + 256) + 3 * 256 \
        + (256 * 1024 + 1024) + (1024 * 256 + 256) + 512 + (256 * 10 + 10)
    n_par = count(model)
    print(f"  ChunkTransformer(tok_out=10, time_emb='dp'): {n_par:,} parameters, DP-T hand count {dpt_hand:,}")

    model.eval()
    f = jax.jit(lambda m, tok, obs, k: m(tok, obs, k))
    key = jax.random.split(jax.random.PRNGKey(3), 6)
    tok, obs = jax.random.normal(key[0], (n, 10, 10)), jax.random.normal(key[1], (n, 2, 53))
    k = jax.random.randint(key[2], (n,), 0, K).astype(jnp.float32)
    y = f(model, tok, obs, k)
    # Causal: changing token j must leave tokens < j exactly unchanged, and change tokens >= j.
    causal_before, causal_after = 0.0, np.inf
    for j in range(10):
        dy = jnp.abs(f(model, tok.at[:, j].add(1.0), obs, k) - y).max((0, 2))
        causal_before = max(causal_before, float(dy[:j].max()) if j else 0.0)
        causal_after = min(causal_after, float(dy[j:].min()))
    # Memory mask: obs_1 must not reach token 0; obs_0 and the step k must reach all tokens.
    d1 = jnp.abs(f(model, tok, obs.at[:, 1].add(1.0), k) - y).max((0, 2))
    d0 = jnp.abs(f(model, tok, obs.at[:, 0].add(1.0), k) - y).max((0, 2))
    dk = jnp.abs(f(model, tok, obs, (k + 1.0) % K) - y).max((0, 2))
    print(f"  output {tuple(y.shape)} finite {bool(jnp.isfinite(y).all())}; causal: max change before j "
          f"{causal_before:.1e}, min change at/after j {causal_after:.1e}")
    print(f"  memory mask: obs_1 change -> token 0 {float(d1[0]):.1e}, tokens 1-9 min {float(d1[1:].min()):.1e}; "
          f"obs_0 change -> min over tokens {float(d0.min()):.1e}; k change -> min over tokens {float(dk.min()):.1e}")

    # Train mode (dropout on): the eps-prediction MSE has finite gradients that reach every parameter array.
    model.train()
    sched = ddpm.make_schedule(K)
    x0 = jax.random.uniform(key[3], (n, 10, 10), minval=-1.0, maxval=1.0)
    eps = jax.random.normal(key[4], (n, 10, 10))
    ki = jax.random.randint(key[5], (n,), 0, K)
    xk = ddpm.add_noise(sched, x0, eps, ki)
    l, g = nnx.value_and_grad(lambda m: ((m(xk, obs, ki.astype(jnp.float32)) - eps) ** 2).mean())(model)
    leaves = jax.tree.leaves(g)
    finite = all(bool(jnp.isfinite(a).all()) for a in leaves)
    zero = sum(int(not jnp.any(a != 0)) for a in leaves)
    print(f"  train-mode eps MSE {float(l):.3f}, {len(leaves)} gradient arrays, finite {finite}, all-zero {zero}")
    # jnp.exp and torch.exp differ by up to 1 ulp in the float32 frequencies, scaled by k <= 99 (both ~1e-5 from float64).
    return {"dp time emb": e_emb < 1e-5, "params": n_par == dpt_hand, "finite": bool(jnp.isfinite(y).all()),
            "causal": causal_before == 0.0 and causal_after > 0.0,
            "memory mask": float(d1[0]) == 0.0 and float(d1[1:].min()) > 0.0 and float(d0.min()) > 0.0
            and float(dk.min()) > 0.0,
            "gradients": finite and zero == 0}


def check_loss_and_sampler(n=1000):
    """Stage 4: loss weights, and the sampler oracle on training chunks (DDPM-100 and DDIM-10).

    Args:
        n (int): Number of training chunks.

    Returns:
        dict: Pass flag per check.
    """
    sched = ddpm.make_schedule(K)
    demos = cl.load_demos(DATA)
    ch = cl.make_chunks(demos, cl.fit_stats(demos))
    rows = np.random.default_rng(0).choice(len(ch["pos"]), n, replace=False)
    x0 = ddpm.encode(*(jnp.asarray(ch[c][rows]) for c in ("pos", "rot", "grip")))
    obs = jnp.zeros((n, 2, 53))
    key = jax.random.split(jax.random.PRNGKey(5), 3)

    # Weights: with a zero model the loss is mean(eps^2), so terms @ WEIGHTS must equal the plain 100-coordinate mean.
    eps = jax.random.normal(key[0], x0.shape)
    k = jax.random.randint(key[1], (n,), 0, K)
    terms = ddpm.loss(lambda x, o, kf: jnp.zeros_like(x), sched, x0, eps, k, obs)
    e_w = float(jnp.abs(terms @ ddpm.WEIGHTS - (eps ** 2).mean((1, 2))).max())

    # Oracle: the true eps of x_k for the known x0.
    def oracle(x, o, kf):
        ab = jnp.asarray(sched.alpha_bar)[kf.astype(jnp.int32)][:, None, None]
        return (x - jnp.sqrt(ab) * x0) / jnp.sqrt(1.0 - ab)

    l_oracle = float(ddpm.loss(oracle, sched, x0, eps, k, obs).max())
    print(f"stage 4: loss weights max err {e_w:.1e}; oracle loss max {l_oracle:.1e}")
    # At k = 0 the DDPM step returns c0 * x0_hat with c0 = beta_0 / (1 - alpha_bar_0): 1 in exact arithmetic,
    # 1 + 1.4e-5 in float32 (as in diffusers), so the DDPM limit applies to |x - c0 x0|.
    c0 = np.float32(sched.betas[0]) / (np.float32(1.0) - sched.alpha_bar[0])
    x_ddpm = jax.jit(lambda kk: ddpm.sample(oracle, sched, kk, obs))(key[2])
    x_ddim = jax.jit(lambda kk: ddpm.sample(oracle, sched, kk, obs, 10))(key[2])
    e_ddpm_raw, e_ddpm = float(jnp.abs(x_ddpm - x0).max()), float(jnp.abs(x_ddpm - c0 * x0).max())
    e_ddim = float(jnp.abs(x_ddim - x0).max())
    print(f"  oracle sampler on {n} training chunks: DDPM-100 max |x - c0 x0| {e_ddpm:.1e} "
          f"(raw |x - x0| {e_ddpm_raw:.1e}, c0 = 1 {c0 - 1:+.1e}); DDIM-10 max |x - x0| {e_ddim:.1e}")
    return {"loss weights": e_w < 1e-6, "oracle loss": l_oracle < 1e-6,
            "oracle ddpm-100": e_ddpm < 1e-5, "oracle ddim-10": e_ddim < 1e-5}


STAGES = {1: check_schedule, 2: check_rot6d_and_actions, 3: check_model, 4: check_loss_and_sampler}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="*", default=sorted(STAGES))
    args = ap.parse_args()
    results = {}
    for s in args.stages:
        results.update({f"stage {s} {k}": v for k, v in STAGES[s]().items()})
    print()
    for k, v in results.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")


if __name__ == "__main__":
    main()
