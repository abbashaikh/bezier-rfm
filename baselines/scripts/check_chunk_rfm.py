"""H50: pre-training checks of the dense-chunk RFM-T (docs/tool_hang/chunk_rfm_implementation_plan.md).

Run from the repo root:
    uv run python baselines/scripts/check_chunk_rfm.py               # all stages
    uv run python baselines/scripts/check_chunk_rfm.py --stages 2    # one stage
    uv run python baselines/scripts/check_chunk_rfm.py --stages 7    # executor oracle replay in MuJoCo (not in the default set)
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx
from scipy.spatial.transform import Rotation

from baselines.common import demos as cl
from bezier_rfm.datasets.split import val_demos
from bezier_rfm.fitting import so3
from baselines.chunk_rfm import flow as chunk
from bezier_rfm.manifolds import pose
from bezier_rfm.models.chunk_transformer import ChunkTransformer

OUT = Path("docs/tool_hang/h50")
DATA = "data/robomimic/datasets/tool_hang/ph/low_dim_abs.hdf5"
DELTAS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 0.0]
# Light-mode categorical slots 1 and 2 of the dataviz reference palette.
BLUE, ORANGE = "#257de0", "#f47230"


def _old_log(r):
    # so3.log before the near-pi branch (commit 39ab808), for the regression check.
    w = so3.vee(r)
    c = 0.5 * (jnp.trace(r) - 1.0)
    s2 = w @ w
    small = (s2 < so3.SMALL) & (c > 0.0)
    s = jnp.sqrt(jnp.where(small, 1.0, s2))
    factor = jnp.where(small, 1.0 + s2 / 6.0 + 3.0 * s2**2 / 40.0, jnp.arctan2(s, c) / s)
    return factor * w


def check_log_near_pi(n_random=1000):
    """Check 1: float32 sweep of so3.log at angles pi - delta over coordinate and random axes.

    Args:
        n_random (int): Number of random axes.

    Returns:
        bool: True if every delta passes.
    """
    eye = np.eye(3)
    axes = np.concatenate([eye, -eye, np.random.default_rng(0).normal(size=(n_random, 3))])
    axes = jnp.asarray(axes / np.linalg.norm(axes, axis=1, keepdims=True), jnp.float32)
    exp, log, old = (jax.jit(jax.vmap(f)) for f in (so3.exp, so3.log, _old_log))
    ok, rows = True, []
    print("check 1: so3.log near pi (float32)")
    print(f"  {'delta':>8} {'finite':>6} {'max |Exp(w)-R|_F':>18} {'max |w| - pi':>13} {'old log |Exp(w)-R|_F':>21}")
    for d in DELTAS:
        r = exp(jnp.float32(np.pi - d) * axes)
        w, w_old = log(r), old(r)
        finite = bool(jnp.isfinite(w).all())
        err = float(jnp.linalg.norm(exp(w) - r, axis=(1, 2)).max())
        over = float(jnp.linalg.norm(w, axis=1).max() - np.pi)
        e_old = jnp.linalg.norm(exp(w_old) - r, axis=(1, 2))
        # NaN in the old log counts as the largest possible error, 2 sqrt(2).
        e_old = float(jnp.where(jnp.isfinite(e_old), e_old, 2 * np.sqrt(2)).max())
        good = finite and err < 1e-5 and over <= 1e-5
        ok &= good
        rows.append((d, err, e_old))
        print(f"  {d:8.0e} {finite!s:>6} {err:18.2e} {over:13.2e} {e_old:21.2e}  {'pass' if good else 'FAIL'}")
    plot_sweep(rows)
    return ok


def plot_sweep(rows):
    """Plot the round-trip error of the old and new log against delta.

    Args:
        rows (list): (delta, new error, old error) per delta.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    # delta = 0 is drawn at 1e-8 on the log axis.
    d = np.array([r[0] or 1e-8 for r in rows])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.loglog(d, [max(r[2], 1e-9) for r in rows], "o-", color=ORANGE, lw=2, ms=8, label="old log")
    ax.loglog(d, [max(r[1], 1e-9) for r in rows], "o-", color=BLUE, lw=2, ms=8, label="new log")
    ax.axhline(1e-5, color="0.6", lw=1, ls="--")
    ax.text(1.2e-8, 1.4e-5, "limit 1e-5", color="0.35", fontsize=8)
    ax.set_xlabel("delta = pi - theta (rad); rightmost point is delta = 0")
    ax.set_ylabel("max |Exp(Log R) - R|_F")
    ax.set_title("so3.log round trip near pi, float32, 1006 axes", fontsize=10)
    ax.invert_xaxis()
    ax.grid(True, which="major", color="0.92", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "stage1_log_near_pi.png", dpi=150)
    plt.close(fig)


def check_log_grad_identity(h=1e-3):
    """Check 2: jacrev(so3.log) at the identity is finite and matches central differences.

    Args:
        h (float): Finite-difference step.

    Returns:
        bool: True if the check passes.
    """
    eye = jnp.eye(3)
    jac = np.asarray(jax.jacrev(so3.log)(eye))
    fd = np.zeros((3, 3, 3))
    for a in range(3):
        for b in range(3):
            e = jnp.zeros((3, 3)).at[a, b].set(h)
            fd[:, a, b] = (np.asarray(so3.log(eye + e)) - np.asarray(so3.log(eye - e))) / (2 * h)
    finite = bool(np.isfinite(jac).all())
    err = float(np.abs(jac - fd).max())
    ok = finite and err < 1e-5
    print(f"check 2: jacrev(so3.log)(I) finite {finite}, max |jac - central diff| {err:.2e}  {'pass' if ok else 'FAIL'}")
    return ok


def check_log_regression(n=100_000):
    """Check that the new log is bit-identical to the old log for angles below pi - 0.01.

    Args:
        n (int): Number of Haar rotations.

    Returns:
        bool: True if the check passes.
    """
    r = chunk.haar(jax.random.PRNGKey(0), (n,))
    new, old = (np.asarray(jax.jit(jax.vmap(f))(r)) for f in (so3.log, _old_log))
    keep = np.linalg.norm(old, axis=1) < np.pi - 0.01
    diff = float(np.abs(new[keep] - old[keep]).max())
    ok = diff == 0.0
    print(f"regression: {keep.sum()} of {n} Haar rotations below pi - 0.01, max |new - old| {diff:.1e}  "
          f"{'pass' if ok else 'FAIL'}")
    return ok


def check_loader():
    """Stage 2: split, chunk counts, DP-T slicing at interior and boundary anchors, scales, rotations.

    Returns:
        dict: Pass flag per check.
    """
    demos = cl.load_demos(DATA)
    stats = cl.fit_stats(demos)
    ch = cl.make_chunks(demos, stats)
    lens = np.array([len(d["obs"]) for d in demos])
    val = val_demos(len(demos), 0.02, 42)
    is_val = np.isin(ch["demo"], val)
    print(f"stage 2: {len(demos)} demos, val demos {val.tolist()}, {len(ch['demo'])} chunks "
          f"({(~is_val).sum()} train, {is_val.sum()} val), obs_scale {float(stats.obs_scale):.4f}, "
          f"pos_min {np.round(stats.pos_min, 4).tolist()}, pos_max {np.round(stats.pos_max, 4).tolist()}")
    res = {"split": val.tolist() == [17, 87, 130, 153],
           "count": len(ch["demo"]) == 95_762 and is_val.sum() == (lens[val] - 1).sum()}

    # Hand-indexed DP-T slices: obs [t-1, t], actions [t-1 .. t+8], both clipped to the demo.
    lo, hi = np.asarray(stats.pos_min), np.asarray(stats.pos_max)
    start = np.concatenate([[0], np.cumsum(lens - 1)])
    worst = 0.0
    for i in (0, 17, 199):
        n, d = lens[i], demos[i]
        for t in (0, 1, n // 2, n - 3, n - 2):
            row = start[i] + t
            o_idx = [max(t - 1, 0), t]
            a_idx = [min(max(t - 1 + k, 0), n - 1) for k in range(10)]
            a = d["actions"][a_idx]
            pos = (ch["pos"][row] + 1.0) / 2.0 * (hi - lo) + lo
            rot_ref = so3_exp_np(a[:, 3:6])
            worst = max(worst, np.abs(ch["obs"][row] * stats.obs_scale - d["obs"][o_idx]).max(),
                        np.abs(pos - a[:, :3]).max(), np.abs(ch["rot"][row] - rot_ref).max(),
                        np.abs(ch["grip"][row] - a[:, 6]).max())
            assert ch["demo"][row] == i and ch["t"][row] == t
    res["slices"] = worst < 1e-6
    print(f"  slices (3 demos x 5 anchors incl. t = 0, 1, L-3, L-2): max |chunk - hand index| {worst:.1e}")
    print(f"  demo 0, t = 0 action rows {[0] + list(range(9))}; t = L-2 rows "
          f"{[int(min(max(lens[0] - 3 + k, 0), lens[0] - 1)) for k in range(10)]}")

    # Rotations: orthonormal, and Log(R) gives back the stored rotation vector (or its antipode at pi).
    r = ch["rot"].reshape(-1, 3, 3)
    orth = float(np.abs(np.swapaxes(r, 1, 2) @ r - np.eye(3)).max())
    det = float(np.abs(np.linalg.det(r) - 1.0).max())
    stored = np.concatenate([d["actions"][:, 3:6] for d in demos])
    rots = np.concatenate([so3_exp_np(d["actions"][:, 3:6]) for d in demos]).astype(np.float32)
    w = np.asarray(jax.jit(pose.rot_log)(jnp.asarray(rots)))
    err = np.minimum(np.linalg.norm(w - stored, axis=1),
                     np.where(np.linalg.norm(stored, axis=1) > np.pi - 1e-2, np.linalg.norm(w + stored, axis=1), np.inf))
    n_pi = int((np.linalg.norm(stored, axis=1) > np.pi - 1e-2).sum())
    res["rotations"] = orth < 1e-6 and det < 1e-6 and err.max() < 1e-4
    print(f"  rotations: max |R^T R - I| {orth:.1e}, max |det - 1| {det:.1e}; Log round trip on {len(stored)} "
          f"stored rotvecs ({n_pi} within 0.01 of pi): max err {err.max():.1e}")

    pos_rng = (float(ch["pos"].min()), float(ch["pos"].max()))
    obs_rng = (float(ch["obs"].min()), float(ch["obs"].max()))
    res["ranges"] = -1.0 <= pos_rng[0] and pos_rng[1] <= 1.0 and -1.0 <= obs_rng[0] and obs_rng[1] <= 1.0
    print(f"  normalized ranges: pos [{pos_rng[0]:.4f}, {pos_rng[1]:.4f}], obs [{obs_rng[0]:.4f}, {obs_rng[1]:.4f}], "
          f"grip values {np.unique(ch['grip']).tolist()}")
    return res


class _TinyModel(nnx.Module):
    """Stand-in velocity model for the loss and gradient stress test (the real model is Stage 4)."""

    def __init__(self, rngs):
        self.tok, self.obs, self.t = nnx.Linear(10, 7, rngs=rngs), nnx.Linear(106, 7, rngs=rngs), nnx.Linear(1, 7, rngs=rngs)

    def __call__(self, tok, obs, t):
        return self.tok(tok) + self.obs(obs.reshape(obs.shape[0], -1))[:, None] + self.t(t[:, None])[:, None]


def check_stress(n_pairs=1_000_000, batch=10_000):
    """Check 3: Haar pairs through geodesic, loss and value_and_grad in float32, and the geodesic endpoints.

    Args:
        n_pairs (int): Number of (R_0, R_1) pairs, T_P per chunk.
        batch (int): Chunks per batch.

    Returns:
        dict: Pass flag per check.
    """
    graphdef, params = nnx.split(_TinyModel(nnx.Rngs(0)))

    def total(params, x0, x1, t, obs):
        terms, theta = chunk.loss(nnx.merge(graphdef, params), x0, x1, t, obs)
        return (terms @ chunk.WEIGHTS).mean(), (terms, theta)

    @jax.jit
    def run(params, key):
        k0, k1, kt, ko = jax.random.split(key, 4)
        x0, x1 = chunk.sample_prior(k0, batch), chunk.sample_prior(k1, batch)
        t = jax.random.uniform(kt, (batch,))
        obs = jax.random.normal(ko, (batch, 2, 53))
        xt, u = chunk.geodesic(x0, x1, t)
        (l, (terms, theta)), g = jax.value_and_grad(total, has_aux=True)(params, x0, x1, t, obs)
        bad = sum(jnp.sum(~jnp.isfinite(a)) for a in jax.tree.leaves((xt, u, l, terms, g)))
        r_end = x0.rot @ pose.rot_exp(u[..., 3:6])
        e0, _ = chunk.geodesic(x0, x1, jnp.zeros(batch))
        e1, _ = chunk.geodesic(x0, x1, jnp.ones(batch))
        end = jnp.stack([jnp.abs(e0.rot - x0.rot).max(), jnp.abs(e0.pos - x0.pos).max(),
                         jnp.abs(e1.rot - x1.rot).max(), jnp.abs(e1.pos - x1.pos).max(), jnp.abs(e1.grip - x1.grip).max()])
        return (bad, jnp.linalg.norm(r_end - x1.rot, axis=(-2, -1)).max(), theta.max(),
                jnp.sum(theta > np.pi - 1e-2), end)

    n_batch = n_pairs // (batch * chunk.T_P)
    out = [jax.device_get(run(params, jax.random.PRNGKey(1000 + b))) for b in range(n_batch)]
    bad = int(sum(o[0] for o in out))
    rt = float(max(o[1] for o in out))
    th = float(max(o[2] for o in out))
    frac = sum(int(o[3]) for o in out) / n_pairs
    # Endpoint errors: t = 0 rot, pos; t = 1 rot, pos, grip.
    end = np.max([o[4] for o in out], axis=0)
    # Haar angle density (1 - cos theta) / pi gives P(theta > pi - d) = (d + sin d) / pi.
    expect = (1e-2 + np.sin(1e-2)) / np.pi
    sd = np.sqrt(expect * (1 - expect) / n_pairs)
    res = {"stress finite": bad == 0, "stress round trip": rt < 1e-4, "near-pi fraction": abs(frac - expect) < 5 * sd,
           "endpoints": end[[1, 3, 4]].max() < 1e-5 and end[0] == 0.0 and end[2] < 1e-4}
    print(f"check 3: {n_pairs} Haar pairs (float32, {jax.devices()[0].platform}): non-finite values {bad}, "
          f"max |R0 Exp(w) - R1|_F {rt:.1e}, max theta {th:.6f} (pi - theta {np.pi - th:.1e})")
    print(f"  near-pi fraction (theta > pi - 0.01) {frac:.5f}, expected {expect:.5f} +- {sd:.5f}; "
          f"geodesic endpoints max err: t = 0 rot {end[0]:.1e}, pos {end[1]:.1e}; "
          f"t = 1 rot {end[2]:.1e}, pos {end[3]:.1e}, grip {end[4]:.1e}")
    return res


def check_sampler_and_actions(n=2000):
    """Check that the sampler with the true velocity reaches x1, and that to_actions inverts the loader.

    Args:
        n (int): Number of chunk pairs for the oracle sampler.

    Returns:
        dict: Pass flag per check.
    """
    k0, k1 = jax.random.split(jax.random.PRNGKey(7))
    x0, x1 = chunk.sample_prior(k0, n), chunk.sample_prior(k1, n)
    _, u = chunk.geodesic(x0, x1, jnp.zeros(n))
    obs = jnp.zeros((n, 2, 53))
    # The geodesic velocity is constant in the body frame, so the oracle returns u at every step.
    xs = jax.jit(lambda: chunk.sample(lambda tok, o, t: u, x0, obs, 10))()
    e_pos = float(jnp.abs(xs.pos - x1.pos).max())
    e_rot = float(jnp.linalg.norm(pose.rot_log(jnp.swapaxes(xs.rot, -1, -2) @ x1.rot), axis=-1).max())
    e_grip = float(jnp.abs(xs.grip - x1.grip).max())
    print(f"oracle sampler (NFE 10, {n} chunks): max err pos {e_pos:.1e}, rot {e_rot:.1e} rad, grip {e_grip:.1e}")

    demos = cl.load_demos(DATA)[:3]
    stats = cl.fit_stats(cl.load_demos(DATA))
    ch = cl.make_chunks(demos, stats)
    act = chunk.to_actions(chunk.ChunkState(ch["pos"], ch["rot"], ch["grip"]), stats)
    raw = np.concatenate([d["actions"][cl.chunk_index(len(d["actions"]))[1]] for d in demos])
    a_pos = float(np.abs(act[..., :3] - raw[..., :3]).max())
    rel = Rotation.from_rotvec(act[..., 3:6].reshape(-1, 3)).inv() * Rotation.from_rotvec(raw[..., 3:6].reshape(-1, 3))
    a_rot = float(rel.magnitude().max())
    a_norm = float(np.linalg.norm(act[..., 3:6], axis=-1).max())
    a_grip = float(np.abs(act[..., 6] - raw[..., 6]).max())
    print(f"to_actions on {len(raw)} chunks of demos 0-2: max err pos {a_pos * 1e3:.1e} mm, rot {a_rot:.1e} rad, "
          f"grip {a_grip:.1e}; max |rotvec| {a_norm:.6f}")
    return {"oracle sampler": e_pos < 1e-5 and e_rot < 1e-4 and e_grip < 1e-5,
            "to_actions": a_pos < 1e-6 and a_rot < 1e-5 and a_grip == 0.0 and a_norm <= np.pi + 1e-6}


def check_model(n=16):
    """Stage 4: parameter count, causal self-attention, DP-T memory mask, and finite gradients in train mode.

    Args:
        n (int): Batch size.

    Returns:
        dict: Pass flag per check.
    """
    count = lambda m: sum(a.size for a in jax.tree.leaves(nnx.state(m, nnx.Param)))
    model = ChunkTransformer(nnx.Rngs(params=0, dropout=1))
    n_par, n_dpt = count(model), count(ChunkTransformer(nnx.Rngs(params=0, dropout=1), tok_out=10))
    # Hand count of DP-T (Tool Hang low-dim: 10-D action in and out, 53-D obs, 8 layers, width 256).
    layer = 2 * (4 * (256 * 256 + 256)) + 3 * 512 + (256 * 1024 + 1024) + (1024 * 256 + 256)
    dpt_hand = 8 * layer + (10 * 256 + 256) + 10 * 256 + (53 * 256 + 256) + 3 * 256 \
        + (256 * 1024 + 1024) + (1024 * 256 + 256) + 512 + (256 * 10 + 10)
    print(f"stage 4: ChunkTransformer {n_par:,} parameters; with a 10-D head {n_dpt:,}, DP-T hand count {dpt_hand:,}")

    model.eval()
    f = jax.jit(lambda m, tok, obs, t: m(tok, obs, t))
    k = jax.random.split(jax.random.PRNGKey(3), 4)
    tok, obs, t = jax.random.normal(k[0], (n, 10, 10)), jax.random.normal(k[1], (n, 2, 53)), jax.random.uniform(k[2], (n,))
    y = f(model, tok, obs, t)
    # Causal: changing token j must leave tokens < j exactly unchanged, and change tokens >= j.
    causal_before, causal_after = 0.0, np.inf
    for j in range(10):
        dy = jnp.abs(f(model, tok.at[:, j].add(1.0), obs, t) - y).max((0, 2))
        causal_before = max(causal_before, float(dy[:j].max()) if j else 0.0)
        causal_after = min(causal_after, float(dy[j:].min()))
    # Memory mask: obs_1 (the current frame) must not reach token 0; obs_0 must reach all tokens.
    d1 = jnp.abs(f(model, tok, obs.at[:, 1].add(1.0), t) - y).max((0, 2))
    d0 = jnp.abs(f(model, tok, obs.at[:, 0].add(1.0), t) - y).max((0, 2))
    print(f"  output {tuple(y.shape)} finite {bool(jnp.isfinite(y).all())}; causal: max change before j {causal_before:.1e}, "
          f"min change at/after j {causal_after:.1e}")
    print(f"  memory mask: obs_1 change -> token 0 {float(d1[0]):.1e}, tokens 1-9 min {float(d1[1:].min()):.1e}; "
          f"obs_0 change -> min over tokens {float(d0.min()):.1e}")

    # Train mode (dropout on): loss gradients are finite and reach every parameter array.
    model.train()
    x0, x1 = chunk.sample_prior(k[3], n), chunk.sample_prior(jax.random.PRNGKey(4), n)

    def total(m):
        terms, _ = chunk.loss(m, x0, x1, t, obs)
        return (terms @ chunk.WEIGHTS).mean()

    l, g = nnx.value_and_grad(total)(model)
    leaves = jax.tree.leaves(g)
    finite = all(bool(jnp.isfinite(a).all()) for a in leaves)
    zero = sum(int(not jnp.any(a != 0)) for a in leaves)
    print(f"  train-mode loss {float(l):.3f}, {len(leaves)} gradient arrays, finite {finite}, all-zero {zero}")
    return {"params": n_dpt == dpt_hand and 8.5e6 < n_par < 9.5e6, "finite": bool(jnp.isfinite(y).all()),
            "causal": causal_before == 0.0 and causal_after > 0.0,
            "memory mask": float(d1[0]) == 0.0 and float(d1[1:].min()) > 0.0 and float(d0.min()) > 0.0,
            "gradients": finite and zero == 0}


def check_executor_oracle(demos=("demo_0", "demo_1", "demo_2")):
    """Stage 7: an oracle policy that returns the demo's own DP-T chunks must execute exactly the demo's actions.

    Args:
        demos (tuple): Demo names to replay from their stored start states.

    Returns:
        dict: Pass flag per check.
    """
    import h5py

    from bezier_rfm.eval.rollout import rollout
    from eval_chunk import ROOT, ChunkExecutor

    acts = {f"demo_{i}": d["actions"].astype(float) for i, d in enumerate(cl.load_demos(DATA)) if f"demo_{i}" in demos}

    def policy(requests):
        out = []
        for r in requests:
            a = acts[r["demo"]]
            # The executor has sent 8 * call actions; the chunk starts one step before.
            k = 8 * r["call"]
            out.append({"actions": a[np.clip(k - 1 + np.arange(10), 0, len(a) - 1)]})
        return out

    with h5py.File(DATA, "r") as f:
        env_args = f["data"].attrs["env_args"]
    jobs = [{"demo": d} for d in demos]
    res = rollout(env_args, str(ROOT / "low_dim_v15.hdf5"), jobs, policy, n_envs=len(jobs), batch_size=len(jobs),
                  max_steps=max(len(a) for a in acts.values()), stop_on_success=True, executor_cls=ChunkExecutor)
    ok = True
    for r in res:
        a, n = acts[r["demo"]], min(r["steps"], len(acts[r["demo"]]))
        # Past the demo's end, DP-T edge padding repeats its last action.
        diff = max(float(np.abs(r["actions"][:n] - a[:n]).max()), float(np.abs(r["actions"][n:] - a[-1]).max(initial=0.0)))
        obs_ok = all(np.array_equal(f, [max(8 * c - 1, 0), 8 * c]) for c, f in
                     enumerate([[max(s - 1, 0), s] for s in r["call_steps"]]))
        ok &= diff == 0.0 and np.array_equal(r["call_steps"], 8 * np.arange(len(r["call_steps"]))) and obs_ok
        print(f"stage 7 oracle {r['demo']}: {r['steps']} steps ({len(a)} in demo), max |executed - demo action| {diff:.1e}, "
              f"policy calls at steps {r['call_steps'][:3].tolist()}.., success {r['success']} (step {r['first_success_step']})")
    return {"oracle replay": ok}


def so3_exp_np(w):
    """Map rotation vectors to rotation matrices with SciPy, as the loader does.

    Args:
        w (np.ndarray): Rotation vectors, shape (n, 3).

    Returns:
        np.ndarray: Rotation matrices, shape (n, 3, 3).
    """
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(w).as_matrix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="*", default=[1, 2, 3, 4])
    args = ap.parse_args()
    results = {}
    if 1 in args.stages:
        results.update({"check 1": check_log_near_pi(), "check 2": check_log_grad_identity(),
                        "regression": check_log_regression()})
    if 2 in args.stages:
        results.update({f"stage 2 {k}": v for k, v in check_loader().items()})
    if 3 in args.stages:
        results.update({f"stage 3 {k}": v for k, v in {**check_stress(), **check_sampler_and_actions()}.items()})
    if 4 in args.stages:
        results.update({f"stage 4 {k}": v for k, v in check_model().items()})
    if 7 in args.stages:
        results.update({f"stage 7 {k}": v for k, v in check_executor_oracle().items()})
    print("summary: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in results.items()))
    if not all(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
