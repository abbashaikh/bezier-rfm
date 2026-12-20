"""Timing diagnosis of the non-uniform Bézier policies against uniform-bezier, offline on held-out and training demos:
Test A (2x2 pose-timing swap) and Test B (multi-sample consistency) (docs/tool_hang/tmp/timing_diagnosis_plan.md §3, §4).

Run from the repo root:
    uv run python scripts/tmp/diagnose_timing.py
    uv run python scripts/tmp/diagnose_timing.py --tests b           # Test B only; Test A results in the JSON are kept
    uv run python scripts/tmp/diagnose_timing.py --wbase-run ""      # wlowtau and uniform-bezier only
"""

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from flax import nnx  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines.chunk_rfm import flow as chunk  # noqa: E402
from baselines.uniform_bezier import loader as ub  # noqa: E402
from bezier_rfm.datasets import nonuniform_bezier_loader as nb  # noqa: E402
from bezier_rfm.datasets.demos import load_obs  # noqa: E402
from bezier_rfm.datasets.split import load_stats  # noqa: E402
from bezier_rfm.flow_matching import nonuniform_bezier as nub  # noqa: E402
from bezier_rfm.models.chunk_transformer import ChunkTransformer  # noqa: E402
from bezier_rfm.training import load_params  # noqa: E402
import old_nonuniform_bezier as nub0  # noqa: E402
import old_nonuniform_bezier_loader as nb0  # noqa: E402

ROOT = Path("data/robomimic/datasets/tool_hang/ph")
HZN = 8  # common fixed horizon, ticks
PATH_ROWS = 20  # GT polyline rows after the anchor for the time-free path error
DT = nb.DT

decode_nub = jax.jit(nb.decode_steps, static_argnames="m")
decode_ub = jax.jit(ub.decode_steps)


def load_gt(data, rest_start, fits_dir, demos):
    """Load the GT windows, observations and commanded rows of all valid anchors.

    Args:
        data (Path): Raw absolute-action file.
        rest_start (Path): File whose actions[0, :6] is the start pose.
        fits_dir (Path): Tail-free local window fits, or g0 S-fits of a free-tau0 run.
        demos (list): Demo indices.

    Returns:
        dict: obs (N, 2, 53), pos (N, T_P, 3) m, rot, grip, tau (N, T_P) s, demo (N,), t (N,), target (N, HZN, 7),
            poly (N, PATH_ROWS + 1, 3), speed (N,) m/s.
    """
    obs = load_obs(data, demos)
    if (fits_dir / f"demo_{demos[0]}_g0.hdf5").exists():
        # Global S-fit (free tau0) runs: windows cut from one g0 fit per demo, as in their training.
        w = nb0.make_windows(obs, nb0.load_fits(fits_dir, demos), demos)
        w["valid_mask"] = np.ones(w["tau"].shape, bool)
    else:
        w = nb.load_windows(fits_dir, obs, demos)
    target, poly, speed, keep = [], [], [], []
    with h5py.File(data, "r") as f, h5py.File(rest_start, "r") as g:
        for d, o in zip(demos, obs):
            raw = f[f"data/demo_{d}/actions"][()]
            start = g[f"data/demo_{d}/actions"][0]
            # Row t of aug is the command at t_now = 0.05 t; window t's tick k targets aug[t + k] (as the fits).
            aug = np.concatenate([np.r_[start[:6], raw[0, 6]][None], raw])
            sel = w["demo"] == d
            t = w["t"][sel]
            ok = w["valid_mask"][sel].all(1) & (t + HZN <= len(aug) - 1)
            keep.append(np.flatnonzero(sel)[ok])
            t = t[ok]
            target.append(aug[t[:, None] + np.arange(1, HZN + 1)])
            poly.append(aug[np.minimum(t[:, None] + np.arange(PATH_ROWS + 1), len(aug) - 1), :3])
            v = np.linalg.norm(np.diff(aug[:, :3], axis=0), axis=1) / DT  # v[j - 1]: speed from row j - 1 to j
            speed.append(v[t[:, None] + np.arange(HZN)].mean(1))
    keep = np.concatenate(keep)
    out = {k: w[k][keep] for k in ("obs", "pos", "rot", "grip", "tau", "demo", "t")}
    return {**out, "target": np.concatenate(target), "poly": np.concatenate(poly), "speed": np.concatenate(speed)}


def load_model(run, kind):
    """Build a ChunkTransformer and load the last EMA checkpoint of a run.

    Args:
        run (Path): Run directory.
        kind (str): "nub" or "nub0" (non-uniform, 11 -> 8 tokens) or "ub" (uniform, 10 -> 7 tokens).

    Returns:
        tuple: Model (nnx.Module, eval mode), stats (NamedTuple), config (dict).
    """
    cfg = json.loads((run / "config.json").read_text())
    rngs = nnx.Rngs(params=0, dropout=0)
    if kind != "ub":
        stats, _ = load_stats(run / "stats.json", cls=nub.NonUniformStats)
        model = ChunkTransformer(rngs, tok_in=11, tok_out=8, t_p=cfg["t_p"], dropout=cfg["dropout"])
    else:
        stats, _ = load_stats(run / "stats.json", cls=chunk.ChunkStats)
        model = ChunkTransformer(rngs, t_p=cfg["t_p"], dropout=cfg["dropout"])
    load_params(model, run / f"ema_{cfg['steps']}.pkl")
    model.eval()
    return model, stats, cfg


def sample_tokens(model, stats, kind, obs, s, nfe, seed, batch):
    """Draw s samples per observation and return their tokens in metres and seconds.

    Args:
        model (nnx.Module): EMA model.
        stats (NamedTuple): Scales of the run.
        kind (str): "nub" (tau0 held at 0), "nub0" (free tau0) or "ub".
        obs (np.ndarray): Observations, shape (N, 2, 53).
        s (int): Samples per observation.
        nfe (int): Sampler steps.
        seed (int): PRNG seed; batch b uses fold_in(seed, b).
        batch (int): Rows per sampler call.

    Returns:
        dict: pos (N s, T_P, 3) m, rot, grip, and tau (N s, T_P) s for "nub"; rows are frame-major.
    """
    @jax.jit
    def run(model, o, key):
        if kind == "nub":
            return nub.sample(model, nub.sample_prior(key, o.shape[0]), o / stats.obs_scale, nfe)
        if kind == "nub0":
            return nub0.sample(model, nub0.sample_prior(key, o.shape[0]), o / stats.obs_scale, nfe)
        return chunk.sample(model, chunk.sample_prior(key, o.shape[0], ub.T_P), o / stats.obs_scale, nfe)

    rows = np.repeat(obs.astype(np.float32), s, axis=0)
    n = len(rows)
    # Pad to whole batches so the sampler compiles once.
    rows = np.concatenate([rows, np.repeat(rows[-1:], (-n) % batch, 0)])
    key = jax.random.PRNGKey(seed)
    parts = [jax.device_get(run(model, jnp.asarray(rows[i:i + batch]), jax.random.fold_in(key, i // batch)))
             for i in range(0, len(rows), batch)]
    x = {k: np.concatenate([getattr(p, k) for p in parts])[:n] for k in parts[0]._fields}
    x["pos"] = nb.unnormalize_pos(x["pos"], stats)
    x["rot"] = x["rot"].astype(np.float64)
    x["grip"] = x["grip"].astype(np.float64)
    if kind != "ub":
        x["tau"] = nb.unnormalize_tau(x["tau"], stats)
    return x


def nub_kind(run):
    """Return "nub" for a run trained with tau0 held at 0, else "nub0"."""
    return "nub" if json.loads((run / "config.json").read_text()).get("fix_tau0") else "nub0"


def batched(fn, arrays, batch, **kw):
    """Apply a jitted function over the rows of arrays in fixed-size padded batches.

    Args:
        fn (callable): Jitted function of the row arrays.
        arrays (list): Arrays with the same leading length n.
        batch (int): Rows per call.
        **kw: Static keyword arguments of fn.

    Returns:
        tuple: Outputs of fn concatenated over rows, leading length n, float64.
    """
    n = len(arrays[0])
    pad = (-n) % batch
    arrays = [np.concatenate([a, np.repeat(a[-1:], pad, 0)]).astype(np.float32) for a in arrays]
    outs = [jax.device_get(fn(*(jnp.asarray(a[i:i + batch]) for a in arrays), **kw)) for i in range(0, n + pad, batch)]
    return tuple(np.concatenate([o[j] for o in outs])[:n].astype(np.float64) for j in range(len(outs[0])))


def decode_nonuniform(pos, rot, grip, tau, batch):
    """Decode non-uniform windows at ticks 1 .. HZN, clamped at t_exec, as the executor plans them.

    Args:
        pos (np.ndarray): Token positions in m, shape (n, T_P, 3).
        rot (np.ndarray): Token rotations, shape (n, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (n, T_P).
        tau (np.ndarray): Token times in s, shape (n, T_P).
        batch (int): Rows per decode call.

    Returns:
        dict: pos (n, HZN, 3) m, rot (n, HZN, 3, 3), grip (n, HZN), n_plan (n,), clamped (n,) bool.
    """
    tau0, h, n_plan, _ = nb.plan_steps(tau)
    p, r = batched(lambda a, b, c, d: decode_nub(a, b, c, d, m=nb.M), [pos, rot, h, tau0], batch)
    g = nb.decode_grip(grip, h, tau0)
    t_exec = tau0 + h[:, :nb.M].sum(1)
    return {"pos": p[:, :HZN], "rot": r[:, :HZN], "grip": g[:, :HZN], "n_plan": n_plan,
            "clamped": t_exec < HZN * DT - 1e-9}


def decode_uniform(pos, rot, grip, batch):
    """Decode uniform 0.15 s windows at ticks 1 .. HZN.

    Args:
        pos (np.ndarray): Token positions in m, shape (n, 9, 3).
        rot (np.ndarray): Token rotations, shape (n, 9, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (n, 9).
        batch (int): Rows per decode call.

    Returns:
        dict: Same keys as decode_nonuniform.
    """
    # The per-axis affine position scale commutes with de Casteljau, so decoding in metres is exact.
    p, r = batched(decode_ub, [pos, rot], batch)
    n = len(pos)
    return {"pos": p[:, :HZN], "rot": r[:, :HZN], "grip": ub.decode_grip(grip)[:, :HZN],
            "n_plan": np.full(n, ub.N_SEG * ub.STRIDE), "clamped": np.zeros(n, bool)}


def path_error(p, poly, chunk_rows=4096):
    """Return the distance of each decoded position to the GT polyline, ignoring time.

    Args:
        p (np.ndarray): Decoded positions in m, shape (n, HZN, 3).
        poly (np.ndarray): GT polyline vertices in m, shape (n, V, 3).
        chunk_rows (int): Rows per vectorized block.

    Returns:
        np.ndarray: Distances in m, shape (n, HZN).
    """
    out = []
    for i in range(0, len(p), chunk_rows):
        pp, vv = p[i:i + chunk_rows, :, None], poly[i:i + chunk_rows, None]
        a, d = vv[:, :, :-1], np.diff(vv, axis=2)
        dd = (d * d).sum(-1)
        # Zero-length segments (repeated last vertex) reduce to the distance to their start point.
        u = np.clip(np.where(dd > 0, ((pp - a) * d).sum(-1) / np.where(dd > 0, dd, 1.0), 0.0), 0.0, 1.0)
        out.append(np.linalg.norm(a + u[..., None] * d - pp, axis=-1).min(-1))
    return np.concatenate(out)


def errors(dec, target, poly):
    """Compare decoded ticks with the commanded rows.

    Args:
        dec (dict): Output of decode_nonuniform or decode_uniform, n rows.
        target (np.ndarray): Commanded rows, shape (n, HZN, 7).
        poly (np.ndarray): GT polyline, shape (n, V, 3).

    Returns:
        dict: pos (n, HZN) mm, rot (n, HZN) deg, grip (n, HZN) bool, path (n, HZN) mm, exec (n, HZN) bool,
            n_plan (n,), clamped (n,).
    """
    n = len(target)
    r_tgt = Rotation.from_rotvec(target[..., 3:6].reshape(-1, 3))
    rel = Rotation.from_matrix(dec["rot"].reshape(-1, 3, 3)).inv() * r_tgt
    return {"pos": 1e3 * np.linalg.norm(dec["pos"] - target[..., :3], axis=-1),
            "rot": np.degrees(rel.magnitude()).reshape(n, HZN),
            "grip": np.where(dec["grip"] > 0.0, 1.0, -1.0) == target[..., 6],
            "path": 1e3 * path_error(dec["pos"], poly),
            "exec": np.arange(1, HZN + 1)[None] <= dec["n_plan"][:, None],
            "n_plan": dec["n_plan"], "clamped": dec["clamped"]}


def describe(x):
    """Return mean, median and p95 of a flat array.

    Args:
        x (np.ndarray): Values.

    Returns:
        dict: mean, median, p95 (float).
    """
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p95": float(np.percentile(x, 95))}


def summarize(e, rows):
    """Summarize the errors of the selected rows on the fixed and executed horizons.

    Args:
        e (dict): Output of errors.
        rows (np.ndarray): Row mask, shape (n,) bool.

    Returns:
        dict: Metrics of the fixed horizons k <= 8 and k <= 4, the executed horizon, the path error and per-k means.
    """
    sub = {k: v[rows] for k, v in e.items()}
    out = {}
    for name, cols in (("fixed8", slice(0, HZN)), ("fixed4", slice(0, 4))):
        out[name] = {"pos_mm": describe(sub["pos"][:, cols]), "rot_deg": describe(sub["rot"][:, cols]),
                     "grip_pct": 100.0 * float(sub["grip"][:, cols].mean())}
    m = sub["exec"]
    out["exec"] = {"pos_mm": describe(sub["pos"][m]), "rot_deg": describe(sub["rot"][m]),
                   "grip_pct": 100.0 * float(sub["grip"][m].mean()), "n_plan_mean": float(sub["n_plan"].mean())}
    out["clamped_frac"] = float(sub["clamped"].mean())
    out["path_mm"] = describe(sub["path"])
    out["per_k"] = {"pos_mm": sub["pos"].mean(0).tolist(), "rot_deg": sub["rot"].mean(0).tolist()}
    return out


def strata(gt, s):
    """Build the frame strata (split x speed tercile) as row masks for s samples per frame.

    Args:
        gt (dict): Output of load_gt.
        s (int): Samples per frame.

    Returns:
        dict: Stratum name -> row mask, shape (N s,) bool.
    """
    lo, hi = np.percentile(gt["speed"], [100 / 3, 200 / 3])
    out = {}
    for split, frames in (("val", gt["is_val"]), ("train", ~gt["is_val"])):
        for speed, sel in (("all", np.ones_like(frames)), ("low", gt["speed"] <= lo), ("high", gt["speed"] >= hi)):
            out[f"{split}_{speed}"] = np.repeat(frames & sel, s)
    return out


def self_check_a1(gt, e_a1, fits_dir):
    """Print per-demo A1 executed-horizon RMS next to the RMS stored in each fit file.

    Args:
        gt (dict): Output of load_gt.
        e_a1 (dict): Errors of A1, one row per frame.
        fits_dir (Path): Tail-free local window fits.

    Returns:
        dict: Per demo, A1 and stored (pos mm, rot deg, grip %).
    """
    out = {}
    print("\nSelf-check A1 (executed horizon, k <= min(n_plan, 8)) vs fit-file h8 attributes:")
    for d in np.unique(gt["demo"]):
        sel = gt["demo"] == d
        m = e_a1["exec"][sel]
        a1 = (float(np.sqrt((e_a1["pos"][sel][m] ** 2).mean())), float(np.sqrt((e_a1["rot"][sel][m] ** 2).mean())),
              100.0 * float(e_a1["grip"][sel][m].mean()))
        ref = (float("nan"),) * 3
        # g0 S-fits store no h8 attributes; the file column is then NaN.
        if (fits_dir / f"demo_{d}.hdf5").exists():
            with h5py.File(fits_dir / f"demo_{d}.hdf5", "r") as f:
                ref = (float(f.attrs["pos_rms_h8_mm"]), float(f.attrs["rot_rms_h8_deg"]), 100.0 * float(f.attrs["grip_agree_h8"]))
        out[int(d)] = {"a1": a1, "fit_file": ref}
        print(f"  demo_{d:<4d} A1 {a1[0]:6.3f} mm {a1[1]:6.3f} deg {a1[2]:7.3f} %   "
              f"file {ref[0]:6.3f} mm {ref[1]:6.3f} deg {ref[2]:7.3f} %   ({sel.sum()} frames)")
    return out


def self_check_uniform(data, rest_start, ub_fits, demos, batch):
    """Decode the GT uniform g0 fits with this script's uniform path and print their error to the commanded rows.

    Args:
        data (Path): Raw absolute-action file.
        rest_start (Path): File whose actions[0, :6] is the start pose.
        ub_fits (Path): Uniform grid fit directory.
        demos (list): Demos with a g0 fit file.
        batch (int): Rows per decode call.

    Returns:
        dict: Per demo, pos RMS (mm), rot RMS (deg), grip agreement (%) and the number of g0 anchors.
    """
    out = {}
    print("\nSelf-check Uniform: GT g0 tokens through decode_uniform vs commanded rows (anchors t % 3 == 0, k <= 8):")
    for d in demos:
        path = ub_fits / f"demo_{d}_g0.hdf5"
        if not path.exists():
            print(f"  demo_{d}: no g0 fit file")
            continue
        with h5py.File(path, "r") as f:
            g0 = {k: f[k][()].astype(np.float64) for k in ub.FIT_KEYS}
            h = f["h"][()]
        if not np.allclose(h, ub.H):
            print(f"  demo_{d}: g0 file is not a uniform {ub.H} s fit (h {h.min():.3f} .. {h.max():.3f} s), skipped")
            continue
        obs = load_obs(data, [d])
        # Only rows t % 3 == 0 use grid 0, so the other grid slots can hold g0 too.
        w = ub.make_windows(obs, [[g0] * ub.GRIDS], [d])
        with h5py.File(data, "r") as f, h5py.File(rest_start, "r") as g:
            raw = f[f"data/demo_{d}/actions"][()]
            start = g[f"data/demo_{d}/actions"][0]
        aug = np.concatenate([np.r_[start[:6], raw[0, 6]][None], raw])
        t = w["t"]
        sel = (t % ub.GRIDS == 0) & (t + HZN <= len(aug) - 1)
        t = t[sel]
        target = aug[t[:, None] + np.arange(1, HZN + 1)]
        poly = aug[np.minimum(t[:, None] + np.arange(PATH_ROWS + 1), len(aug) - 1), :3]
        e = errors(decode_uniform(w["pos"][sel], w["rot"][sel], w["grip"][sel], batch), target, poly)
        out[int(d)] = (float(np.sqrt((e["pos"] ** 2).mean())), float(np.sqrt((e["rot"] ** 2).mean())),
                       100.0 * float(e["grip"].mean()), int(sel.sum()))
        print(f"  demo_{d:<4d} {out[int(d)][0]:6.3f} mm {out[int(d)][1]:6.3f} deg {out[int(d)][2]:7.3f} %  ({sel.sum()} anchors)")
    return out


def deltas(res, model):
    """Compute the decomposition deltas of one non-uniform model per stratum.

    Args:
        res (dict): Variant -> stratum -> summary.
        model (str): Non-uniform model name.

    Returns:
        dict: Stratum -> delta name -> value (fixed8 means in mm / deg, path means in mm).
    """
    out = {}
    for st in res["A1"]:
        g = lambda v, h, q: res[v][st][h][q]["mean"]
        a1, a2, a3, a4, u = "A1", f"{model}/A2", f"{model}/A3", f"{model}/A4", "uniform"
        d = {}
        for h in ("fixed8", "fixed4"):
            for q in ("pos_mm", "rot_deg"):
                d[f"{h}_{q}_timing_A2-A1"] = g(a2, h, q) - g(a1, h, q)
                d[f"{h}_{q}_pose_A3-U"] = g(a3, h, q) - g(u, h, q)
                d[f"{h}_{q}_interaction"] = g(a4, h, q) - g(a2, h, q) - g(a3, h, q) + g(a1, h, q)
        d["path_mm_A3-U"] = res[a3][st]["path_mm"]["mean"] - res[u][st]["path_mm"]["mean"]
        d["path_mm_A4-U"] = res[a4][st]["path_mm"]["mean"] - res[u][st]["path_mm"]["mean"]
        out[st] = d
    return out


def print_table(res, dl, models):
    """Print the compact per-stratum table and the deltas.

    Args:
        res (dict): Variant -> stratum -> summary.
        dl (dict): Model -> stratum -> deltas.
        models (list): Non-uniform model names.
    """
    variants = ["A1"] + [f"{m}/A{i}" for m in models for i in (2, 3, 4)] + ["uniform"]
    for st in res["A1"]:
        print(f"\n== {st} ({res['A1'][st]['n_frames']} frames) ==")
        print(f"{'variant':<16}{'pos8 mean':>10}{'med':>7}{'p95':>7}{'rot8 mean':>10}{'p95':>7}{'grip8%':>8}"
              f"{'pos4':>7}{'path':>7}{'exec pos':>9}{'exec rot':>9}{'n_plan':>7}{'clamp':>7}")
        for v in variants:
            r = res[v][st]
            f8, f4, ex = r["fixed8"], r["fixed4"], r["exec"]
            print(f"{v:<16}{f8['pos_mm']['mean']:10.2f}{f8['pos_mm']['median']:7.2f}{f8['pos_mm']['p95']:7.1f}"
                  f"{f8['rot_deg']['mean']:10.2f}{f8['rot_deg']['p95']:7.2f}{f8['grip_pct']:8.2f}"
                  f"{f4['pos_mm']['mean']:7.2f}{r['path_mm']['mean']:7.2f}{ex['pos_mm']['mean']:9.2f}"
                  f"{ex['rot_deg']['mean']:9.2f}{ex['n_plan_mean']:7.2f}{r['clamped_frac']:7.3f}")
        for m in models:
            d = dl[m][st]
            print(f"  {m}: pos8 timing {d['fixed8_pos_mm_timing_A2-A1']:+.2f} pose-vs-U {d['fixed8_pos_mm_pose_A3-U']:+.2f} "
                  f"interaction {d['fixed8_pos_mm_interaction']:+.2f} mm | rot8 timing {d['fixed8_rot_deg_timing_A2-A1']:+.2f} "
                  f"pose-vs-U {d['fixed8_rot_deg_pose_A3-U']:+.2f} interaction {d['fixed8_rot_deg_interaction']:+.2f} deg | "
                  f"path A3-U {d['path_mm_A3-U']:+.2f} A4-U {d['path_mm_A4-U']:+.2f} mm")


def plot(res, models, path):
    """Plot mean pos and rot error per tick for A1..A4 and Uniform, per split and speed tercile.

    Args:
        res (dict): Variant -> stratum -> summary.
        models (list): Non-uniform model names; the first is solid, the second dashed.
        path (Path): Output PNG.
    """
    cols = ["val_low", "val_high", "train_low", "train_high"]
    k = np.arange(1, HZN + 1) * DT
    colors = {"A2": "#257de0", "A3": "#f47230", "A4": "#00b894"}
    styles = ["-", "--"]
    fig, axes = plt.subplots(2, len(cols), figsize=(4.2 * len(cols), 7.0), sharex=True, sharey="row")
    for j, st in enumerate(cols):
        for i, (q, unit) in enumerate((("pos_mm", "pos error (mm)"), ("rot_deg", "rot error (deg)"))):
            ax = axes[i, j]
            ax.plot(k, res["A1"][st]["per_k"][q], color="#9c9c9c", lw=2, label="A1 GT pose + GT tau")
            for m, ls in zip(models, styles):
                for v, lab in (("A2", "GT pose + pred tau"), ("A3", "pred pose + GT tau"), ("A4", "pred pose + pred tau")):
                    ax.plot(k, res[f"{m}/{v}"][st]["per_k"][q], color=colors[v], ls=ls, lw=2, label=f"{v} {lab} ({m})")
            ax.plot(k, res["uniform"][st]["per_k"][q], color="#1f1f1f", lw=2, ls=":", label="Uniform (uniform-bezier)")
            ax.grid(alpha=0.25, lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(f"{st.replace('_', ', ')} speed ({res['A1'][st]['n_frames']} frames)", fontsize=10)
            if i == 1:
                ax.set_xlabel("time after anchor (s)")
            if j == 0:
                ax.set_ylabel(unit)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Test A: mean error per tick (fixed horizon, clamped at t_exec)", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 0.97))
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")


def run_test_a(args, gt, runs, data, fits_dir, t_start):
    """Run Test A on all frames, print its tables and save its plot.

    Args:
        args (Namespace): Command-line arguments.
        gt (dict): Output of load_gt with is_val.
        runs (dict): Non-uniform model name -> run directory.
        data (Path): Raw absolute-action file.
        fits_dir (Path): Tail-free local window fits.
        t_start (float): Start time of the script, s.

    Returns:
        dict: Test A results for the JSON file.
    """
    s = args.s_a
    print(f"\n#### Test A: {len(gt['t'])} frames ({gt['is_val'].sum()} val, {(~gt['is_val']).sum()} train), {s} samples per frame")
    # A1 is deterministic: one row per frame, repeated over the samples for the shared strata.
    e_a1 = errors(decode_nonuniform(gt["pos"], gt["rot"], gt["grip"], gt["tau"], args.batch), gt["target"], gt["poly"])
    rep = lambda e: {k: np.repeat(v, s, axis=0) for k, v in e.items()}
    tgt, poly = np.repeat(gt["target"], s, 0), np.repeat(gt["poly"], s, 0)
    gt_tok = {k: np.repeat(gt[k], s, 0) for k in ("pos", "rot", "grip", "tau")}
    errs = {"A1": rep(e_a1)}
    for name, run in runs.items():
        kind = nub_kind(run)
        model, stats, rcfg = load_model(run, kind)
        x = sample_tokens(model, stats, kind, gt["obs"], s, rcfg["nfe"], args.seed, args.batch)
        # A2 keeps the GT gripper (pose side); only the knot tau values enter the decode.
        errs[f"{name}/A2"] = errors(decode_nonuniform(gt_tok["pos"], gt_tok["rot"], gt_tok["grip"], x["tau"], args.batch), tgt, poly)
        errs[f"{name}/A3"] = errors(decode_nonuniform(x["pos"], x["rot"], x["grip"], gt_tok["tau"], args.batch), tgt, poly)
        errs[f"{name}/A4"] = errors(decode_nonuniform(x["pos"], x["rot"], x["grip"], x["tau"], args.batch), tgt, poly)
        print(f"{name}: sampled and decoded ({time.time() - t_start:.0f} s)")
    model, stats, rcfg = load_model(args.ub_run, "ub")
    x = sample_tokens(model, stats, "ub", gt["obs"], s, rcfg["nfe"], args.seed, args.batch)
    errs["uniform"] = errors(decode_uniform(x["pos"], x["rot"], x["grip"], args.batch), tgt, poly)
    print(f"uniform: sampled and decoded ({time.time() - t_start:.0f} s)")

    masks = strata(gt, s)
    res = {v: {st: {**summarize(e, m), "n_frames": int(m.sum() // s)} for st, m in masks.items()} for v, e in errs.items()}
    models = list(runs)
    dl = {m: deltas(res, m) for m in models}
    print_table(res, dl, models)
    demos = args.val_demos + args.train_demos
    checks = {"a1": self_check_a1(gt, e_a1, fits_dir),
              "uniform_g0": self_check_uniform(data, args.rest_start, args.ub_fits, [d for d in demos if d in (0, 17)],
                                               args.batch)}
    plot(res, models, args.out_dir / f"timing_test_a{args.tag}.png")
    return {"variants": res, "deltas": dl, "self_checks": checks,
            "speed_terciles_mps": np.percentile(gt["speed"], [100 / 3, 200 / 3]).tolist()}


def select_frames(gt, demos, n):
    """Pick n frames evenly spaced over the valid frames of the given demos (n / len(demos) per demo).

    Args:
        gt (dict): Output of load_gt.
        demos (list): Demo indices.
        n (int): Number of frames.

    Returns:
        np.ndarray: Frame indices into gt, shape (n,).
    """
    out = []
    for d in demos:
        idx = np.flatnonzero(gt["demo"] == d)
        out.append(idx[np.linspace(0, len(idx) - 1, n // len(demos)).round().astype(int)])
    return np.concatenate(out)


def rank_corr(a, b):
    """Return the Spearman correlation of a and b along the last axis.

    Args:
        a (np.ndarray): Values, shape (..., M).
        b (np.ndarray): Values, shape (..., M).

    Returns:
        np.ndarray: Correlations, shape (...).
    """
    ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
    ra, rb = ra - ra.mean(-1, keepdims=True), rb - rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra * ra).sum(-1) * (rb * rb).sum(-1) + 1e-300)


def handle_chord(pos, knots, handles, h):
    """Measure handle-chord geometry of the executed segments.

    Args:
        pos (np.ndarray): Token positions in m, shape (..., T_P, 3).
        knots (np.ndarray): Token indices of q[0..3].
        handles (np.ndarray): Token indices of H1[0..2].
        h (np.ndarray): Durations of segments 0..2 in s, shape (..., 3).

    Returns:
        tuple: ratio v_handle / v_chord (..., 3), cosine (..., 3), chord length in m (..., 3), v_handle of segment 0 (..., 3) m/s.
    """
    q0, q1, hh = pos[..., knots[:3], :], pos[..., knots[1:4], :], pos[..., handles[:3], :]
    dh, dc = hh - q0, q1 - q0
    nh, nc = np.linalg.norm(dh, axis=-1), np.linalg.norm(dc, axis=-1)
    # The ratio 3 |H1 - q| / |q' - q| does not depend on h.
    ratio = 3.0 * nh / np.maximum(nc, 1e-12)
    cos = (dh * dc).sum(-1) / np.maximum(nh * nc, 1e-12)
    return ratio, cos, nc, 3.0 * dh[..., 0, :] / h[..., :1]


def timing_stats(h, h_gt):
    """Summarize the spread and bias of sampled durations per frame.

    Args:
        h (np.ndarray): Sampled durations, shape (F, M).
        h_gt (np.ndarray): GT durations, shape (F,).

    Returns:
        dict: Per-frame arrays std, rel, bias (signed), ratio |bias| / std, covered (all shape (F,)).
    """
    mean, std = h.mean(1), h.std(1)
    lo, hi = np.percentile(h, [5, 95], axis=1)
    bias = mean - h_gt
    return {"std": std, "rel": std / mean, "bias": bias, "ratio": np.abs(bias) / np.maximum(std, 1e-9),
            "covered": (h_gt >= lo) & (h_gt <= hi)}


def med(x):
    """Return the median of an array as a float, NaN if empty."""
    return float(np.median(x)) if np.size(x) else float("nan")


def run_test_b(args, gt, runs, t_start):
    """Run Test B on a frame subset: timing spread and bias, pose-timing coherence, handle-chord geometry, W_90.

    Args:
        args (Namespace): Command-line arguments.
        gt (dict): Output of load_gt with is_val.
        runs (dict): Non-uniform model name -> run directory.
        t_start (float): Start time of the script, s.

    Returns:
        dict: Test B results for the JSON file.
    """
    m_b = args.m_b
    idx = np.concatenate([select_frames(gt, args.val_demos, args.b_val), select_frames(gt, args.train_demos, args.b_train)])
    g = {k: v[idx] for k, v in gt.items()}
    f = len(idx)
    splits = {"val": g["is_val"], "train": ~g["is_val"]}
    print(f"\n#### Test B: {f} frames ({g['is_val'].sum()} val, {(~g['is_val']).sum()} train), {m_b} samples per frame")
    knots, handles = nb.KNOTS, nb.HANDLES
    tau0_gt, h_gt, _, _ = nb.plan_steps(g["tau"])
    # Executed time after t_now; tau0 = 0 in local windows.
    t_gt = tau0_gt + h_gt[:, :nb.M].sum(1)
    # Representation-free velocity: the commanded step between ticks 1 and 2.
    v12_gt = (g["target"][:, 1, :3] - g["target"][:, 0, :3]) / DT
    # Shared GT velocity at t = 0: the first commanded step.
    v_gt = (g["target"][:, 0, :3] - g["poly"][:, 0]) / DT
    gt_ratio, gt_cos, gt_chord, gt_v0 = handle_chord(g["pos"], knots, handles, h_gt[:, :3])
    out = {"frames": {"val": int(g["is_val"].sum()), "train": int((~g["is_val"]).sum())},
           "gt": {}, "models": {}}
    for sp, m in splits.items():
        ok = gt_chord[m] > 1e-3
        out["gt"][sp] = {"ratio_median": [med(gt_ratio[m][:, k][ok[:, k]]) for k in range(3)],
                         "cos_median": [med(gt_cos[m][:, k][ok[:, k]]) for k in range(3)],
                         "v0_err_mps_median": med(np.linalg.norm(gt_v0[m] - v_gt[m], axis=-1)),
                         "T_exec_gt_median_s": med(t_gt[m])}
    per_frame = {}

    for name, kind, run in [(n, nub_kind(r), r) for n, r in runs.items()] + [("uniform", "ub", args.ub_run)]:
        model, stats, rcfg = load_model(run, kind)
        x = sample_tokens(model, stats, kind, g["obs"], m_b, rcfg["nfe"], args.seed + 1, args.batch)
        if kind != "ub":
            dec = decode_nonuniform(x["pos"], x["rot"], x["grip"], x["tau"], args.batch)
            tau0, h, _, raw = nb.plan_steps(x["tau"])
            tau0, h, raw = tau0.reshape(f, m_b), h.reshape(f, m_b, -1), raw.reshape(f, m_b, -1)
            kn, hd = knots, handles
        else:
            dec = decode_uniform(x["pos"], x["rot"], x["grip"], args.batch)
            h = np.full((f, m_b, nb.M), ub.H)
            kn, hd = np.arange(1, ub.T_P, 2), np.arange(2, ub.T_P, 2)
        pos = x["pos"].reshape(f, m_b, -1, 3)
        rot = x["rot"].reshape(f, m_b, -1, 3, 3)
        res = {}
        ratio, cos, chord, v0 = handle_chord(pos, kn, hd, h[..., :3])
        v0_err = np.linalg.norm(v0 - v_gt[:, None], axis=-1)
        v0_speed_ratio = np.linalg.norm(v0, axis=-1) / np.maximum(np.linalg.norm(v_gt, axis=-1), 1e-3)[:, None]
        p = dec["pos"].reshape(f, m_b, HZN, 3)
        v12 = (p[:, :, 1] - p[:, :, 0]) / DT
        v12_err = np.linalg.norm(v12 - v12_gt[:, None], axis=-1)
        v12_ratio = np.linalg.norm(v12, axis=-1) / np.maximum(np.linalg.norm(v12_gt, axis=-1), 1e-3)[:, None]
        q05, q95 = np.percentile(p, [5, 95], axis=1)
        w90 = 1e3 * np.linalg.norm(q95 - q05, axis=-1)
        tgt = g["target"][..., :3]
        cover = ((tgt >= q05) & (tgt <= q95)).all(-1)
        pf = {"w90": w90, "cover": cover}
        for sp, m in splits.items():
            r = {}
            ok = chord[m] > 1e-3
            r["handle_chord"] = {"ratio_median": [med(ratio[m][..., k][ok[..., k]]) for k in range(3)],
                                 "cos_median": [med(cos[m][..., k][ok[..., k]]) for k in range(3)],
                                 "kept_frac": [float(ok[..., k].mean()) for k in range(3)],
                                 "v0_err_mps_median": med(v0_err[m]), "v0_err_mps_mean": float(v0_err[m].mean()),
                                 "v0_speed_ratio_median": med(v0_speed_ratio[m]),
                                 "v12_err_mps_median": med(v12_err[m]), "v12_speed_ratio_median": med(v12_ratio[m])}
            r["w90"] = {"median_mm": np.median(w90[m], 0).tolist(), "gt_cover_pct": (100.0 * cover[m].mean(0)).tolist()}
            res[sp] = r
        if kind != "ub":
            tau = x["tau"].reshape(f, m_b, -1)
            t_exec = tau0 + h[..., :nb.M].sum(-1)
            ts = {"T_exec": timing_stats(t_exec, t_gt), **{f"h{k}": timing_stats(h[..., k], h_gt[:, k]) for k in range(nb.M)}}
            if kind == "nub0":
                ts["tau0"] = timing_stats(tau0, tau0_gt)
            pf["T_exec"] = ts["T_exec"]
            pf["t_exec_samples"] = t_exec
            seg_len = np.linalg.norm(pos[..., knots[1:4], :] - pos[..., knots[:3], :], axis=-1)
            r_rel = np.swapaxes(rot[..., knots[:3], :, :], -1, -2) @ rot[..., knots[1:4], :, :]
            dtheta = Rotation.from_matrix(r_rel.reshape(-1, 3, 3)).magnitude().reshape(f, m_b, 3)
            # Handle tau is not used by the decode; consistency compares it with the raw knot durations.
            tau_err = np.abs(tau[..., handles[:3]] - (tau[..., knots[:3]] + raw[..., :3] / 3.0))
            corr_l, corr_t, keep = [], [], []
            for k in range(3):
                keep.append(ts[f"h{k}"]["rel"] > 0.05)
                corr_l.append(rank_corr(np.moveaxis(seg_len[..., k], 1, -1), h[..., k]))
                corr_t.append(rank_corr(np.moveaxis(dtheta[..., k], 1, -1), h[..., k]))
            keep, corr_l, corr_t = np.stack(keep, 1), np.stack(corr_l, 1), np.stack(corr_t, 1)
            pf["corr_l"], pf["keep"] = corr_l, keep
            for sp, m in splits.items():
                r = res[sp]
                r["timing"] = {key: {"std_ms_median": 1e3 * med(v["std"][m]), "rel_median": med(v["rel"][m]),
                                     "bias_ms_mean": 1e3 * float(v["bias"][m].mean()),
                                     "abs_bias_ms_median": 1e3 * med(np.abs(v["bias"][m])),
                                     "ratio_median": med(v["ratio"][m]), "gt_cover90_pct": 100.0 * float(v["covered"][m].mean())}
                               for key, v in ts.items()}
                cen = lambda a: (a - a.mean(1, keepdims=True))[m]
                r["coherence"] = {
                    "spearman_L_h_median": [med(corr_l[m][:, k][keep[m][:, k]]) for k in range(3)],
                    "spearman_dtheta_h_median": [med(corr_t[m][:, k][keep[m][:, k]]) for k in range(3)],
                    "kept_frac": keep[m].mean(0).tolist(),
                    "pooled_pearson_L_h": [float(np.corrcoef(cen(seg_len[..., k]).ravel(), cen(h[..., k]).ravel())[0, 1])
                                           for k in range(3)],
                    "pooled_pearson_dtheta_h": [float(np.corrcoef(cen(dtheta[..., k]).ravel(), cen(h[..., k]).ravel())[0, 1])
                                                for k in range(3)],
                    "handle_tau_err_ms_median": [1e3 * med(tau_err[m][..., k]) for k in range(3)],
                    "handle_tau_err_ms_p95": [1e3 * float(np.percentile(tau_err[m][..., k], 95)) for k in range(3)]}
        out["models"][name] = res
        per_frame[name] = pf
        print(f"{name}: sampled and decoded ({time.time() - t_start:.0f} s)")
    print_test_b(out, list(runs))
    plot_test_b(out, per_frame, t_gt, splits, list(runs), args.out_dir / f"timing_test_b{args.tag}.png")
    return out


def print_test_b(out, models):
    """Print the compact Test B tables.

    Args:
        out (dict): Test B results.
        models (list): Non-uniform model names.
    """
    for sp in ("val", "train"):
        print(f"\n== Test B {sp} ({out['frames'][sp]} frames) ==")
        print(f"{'timing':<10}{'key':<8}{'std ms':>8}{'rel':>7}{'bias ms':>9}{'|bias| ms':>10}{'|b|/std':>8}{'cover90%':>9}")
        for m in models:
            for key, v in out["models"][m][sp]["timing"].items():
                print(f"{m:<10}{key:<8}{v['std_ms_median']:8.1f}{v['rel_median']:7.3f}{v['bias_ms_mean']:+9.1f}"
                      f"{v['abs_bias_ms_median']:10.1f}{v['ratio_median']:8.2f}{v['gt_cover90_pct']:9.1f}")
        for m in models:
            c = out["models"][m][sp]["coherence"]
            fmt = lambda a, p=2: " ".join(f"{x:+.{p}f}" for x in a)
            print(f"{m}: Spearman(L,h) {fmt(c['spearman_L_h_median'])}  Spearman(dtheta,h) {fmt(c['spearman_dtheta_h_median'])}  "
                  f"kept {fmt(c['kept_frac'])}  pooled(L,h) {fmt(c['pooled_pearson_L_h'])}  pooled(dtheta,h) "
                  f"{fmt(c['pooled_pearson_dtheta_h'])}  handle-tau err ms median {fmt(c['handle_tau_err_ms_median'], 1)} "
                  f"p95 {fmt(c['handle_tau_err_ms_p95'], 1)}")
        gtr = out["gt"][sp]
        print(f"{'GT fit':<10} ratio {' '.join(f'{x:.2f}' for x in gtr['ratio_median'])}  cos "
              f"{' '.join(f'{x:.3f}' for x in gtr['cos_median'])}  v0 err {gtr['v0_err_mps_median']:.3f} m/s")
        for m in models + ["uniform"]:
            hc, w = out["models"][m][sp]["handle_chord"], out["models"][m][sp]["w90"]
            print(f"{m:<10} ratio {' '.join(f'{x:.2f}' for x in hc['ratio_median'])}  cos "
                  f"{' '.join(f'{x:.3f}' for x in hc['cos_median'])}  v0 err {hc['v0_err_mps_median']:.3f} m/s "
                  f"(mean {hc['v0_err_mps_mean']:.3f}), |v0|/|v_gt| {hc['v0_speed_ratio_median']:.2f}, v12 err "
                  f"{hc['v12_err_mps_median']:.3f} m/s, |v12|/|v12_gt| {hc['v12_speed_ratio_median']:.2f} | W90 mm k1 "
                  f"{w['median_mm'][0]:.1f} k4 {w['median_mm'][3]:.1f} k8 {w['median_mm'][7]:.1f}, GT cover % k1 "
                  f"{w['gt_cover_pct'][0]:.0f} k4 {w['gt_cover_pct'][3]:.0f} k8 {w['gt_cover_pct'][7]:.0f}")


def plot_test_b(out, pf, t_gt, splits, models, path):
    """Plot Test B: T_exec bias vs spread, GT coverage, coherence and handle-chord geometry, and W_90 per tick.

    Args:
        out (dict): Test B results.
        pf (dict): Per model, per-frame arrays.
        t_gt (np.ndarray): GT T_exec per frame, shape (F,).
        splits (dict): Split name -> frame mask.
        models (list): Non-uniform model names.
        path (Path): Output PNG.
    """
    split_col = {"val": "#257de0", "train": "#f47230"}
    model_col = {"wlowtau": "#257de0", "wbase": "#f47230", "uniform": "#1f1f1f"}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    # (a) |bias| vs spread of T_exec, wlowtau.
    a = ax[0, 0]
    ts = pf[models[0]]["T_exec"]
    for sp, m in splits.items():
        a.scatter(1e3 * ts["std"][m], 1e3 * np.abs(ts["bias"][m]), s=10, alpha=0.6, color=split_col[sp], label=sp, lw=0)
    lim = 1e3 * max(ts["std"].max(), np.abs(ts["bias"]).max())
    a.plot([0, lim], [0, lim], color="#9c9c9c", lw=1, ls="--", label="|bias| = std")
    a.set_xlabel("std of T_exec over draws (ms)")
    a.set_ylabel("|mean T_exec - GT| (ms)")
    a.set_title(f"(a) T_exec bias vs spread ({models[0]})", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    # (b) GT coverage of the central 90% of draws, per duration.
    a = ax[0, 1]
    keys = ["h0", "h1", "h2", "T_exec"]
    width = 0.8 / (len(models) * 2)
    i = 0
    for mdl in models:
        for sp in ("val", "train"):
            vals = [out["models"][mdl][sp]["timing"][k]["gt_cover90_pct"] for k in keys]
            a.bar(np.arange(len(keys)) + (i - len(models) + 0.5) * width, vals, width * 0.9, color=split_col[sp],
                  alpha=1.0 if mdl == models[0] else 0.45, label=f"{mdl} {sp}")
            i += 1
    a.axhline(90, color="#9c9c9c", lw=1, ls="--")
    a.set_xticks(np.arange(len(keys)), keys)
    a.set_ylabel("GT inside [p5, p95] of draws (%)")
    a.set_ylim(0, 100)
    a.set_title("(b) GT coverage of timing draws", fontsize=10)
    a.legend(frameon=False, fontsize=7, ncol=2)
    # (c) per-frame Spearman(L_k, h_k) distribution, kept frames.
    a = ax[0, 2]
    pos = 0
    ticks, labels = [], []
    for k in range(3):
        for mdl in models:
            for sp, m in splits.items():
                c = pf[mdl]["corr_l"][m][:, k][pf[mdl]["keep"][m][:, k]]
                if len(c):
                    bp = a.boxplot([c], positions=[pos], widths=0.6, showfliers=False, patch_artist=True)
                    bp["boxes"][0].set(facecolor=split_col[sp], alpha=1.0 if mdl == models[0] else 0.45)
                    bp["medians"][0].set(color="#1f1f1f")
                ticks.append(pos)
                labels.append(f"h{k}\n{mdl[:5]}\n{sp[:2]}")
                pos += 1
        pos += 0.6
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(ticks, labels, fontsize=6)
    a.set_ylabel("Spearman(L_k, h_k) over draws")
    a.set_title("(c) within-observation pose-timing coherence", fontsize=10)
    # (d) handle-chord ratio and cosine per segment, val.
    a = ax[1, 0]
    for mdl in models + ["uniform"]:
        a.plot(range(3), out["models"][mdl]["val"]["handle_chord"]["ratio_median"], marker="o", ms=8, lw=2,
               color=model_col.get(mdl, "#00b894"), label=mdl)
    a.plot(range(3), out["gt"]["val"]["ratio_median"], marker="s", ms=8, lw=2, color="#9c9c9c", ls="--", label="GT non-uniform fit")
    a.set_xticks(range(3), ["seg 0", "seg 1", "seg 2"])
    a.set_ylabel("median v_handle / v_chord")
    a.set_title("(d) handle-chord ratio (val)", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    # (e) v0 error vs the first commanded step, per split.
    a = ax[1, 1]
    names = models + ["uniform"]
    for j, sp in enumerate(("val", "train")):
        vals = [out["models"][mdl][sp]["handle_chord"]["v0_err_mps_median"] for mdl in names] + [out["gt"][sp]["v0_err_mps_median"]]
        a.bar(np.arange(len(names) + 1) + (j - 0.5) * 0.38, vals, 0.34, color=split_col[sp], label=sp)
    a.set_xticks(np.arange(len(names) + 1), names + ["GT fit"])
    a.set_ylabel("median |v_handle(0) - v_gt(0)| (m/s)")
    a.set_title("(e) initial velocity error", fontsize=10)
    a.legend(frameon=False, fontsize=8)
    # (f) W_90 per tick, val, with GT coverage as text at k = 8.
    a = ax[1, 2]
    k = np.arange(1, HZN + 1) * DT
    for mdl in names:
        for sp, ls in (("val", "-"), ("train", "--")):
            w = out["models"][mdl][sp]["w90"]
            a.plot(k, w["median_mm"], color=model_col.get(mdl, "#00b894"), ls=ls, lw=2,
                   label=f"{mdl} {sp} (cover k8 {w['gt_cover_pct'][-1]:.0f}%)")
    a.set_xlabel("time after anchor (s)")
    a.set_ylabel("median W_90 (mm)")
    a.set_title("(f) sample spread W_90", fontsize=10)
    a.legend(frameon=False, fontsize=7)
    for a in ax.ravel():
        a.grid(alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Test B: multi-sample consistency", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", choices=["a", "b"], default=["a", "b"])
    ap.add_argument("--nub-run", type=Path, default=Path("checkpoints/nonuniform_local_tau0_wlowtau"))
    ap.add_argument("--wbase-run", default="checkpoints/nonuniform_local_tau0_wbase", help='"" skips it')
    ap.add_argument("--nub-name", default="wlowtau", help="label of --nub-run in tables and the JSON")
    ap.add_argument("--ub-run", type=Path, default=Path("checkpoints/uniform-bezier"))
    ap.add_argument("--val-demos", type=int, nargs="+", default=[17, 87, 130, 153])
    ap.add_argument("--train-demos", type=int, nargs="+", default=[0, 53])
    ap.add_argument("--s-a", type=int, default=8, help="Test A samples per frame")
    ap.add_argument("--m-b", type=int, default=32, help="Test B samples per frame")
    ap.add_argument("--b-val", type=int, default=200, help="Test B val frames")
    ap.add_argument("--b-train", type=int, default=100, help="Test B train frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024, help="rows per sampler and decode call")
    ap.add_argument("--ub-fits", type=Path, default=ROOT / "bezier_u015_reg1e-6_k5",
                    help="uniform 0.15 s grid fits for the uniform self-check (the run config names an S-fit directory)")
    ap.add_argument("--rest-start", type=Path, default=ROOT / "low_dim_abs_q0start.hdf5")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/tool_hang/tmp"))
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    args = ap.parse_args()
    t_start = time.time()

    cfg = json.loads((args.nub_run / "config.json").read_text())
    data, fits_dir = Path(cfg["data"]), Path(cfg["fits_dir"])
    gt = load_gt(data, args.rest_start, fits_dir, args.val_demos + args.train_demos)
    gt["is_val"] = np.isin(gt["demo"], args.val_demos)
    runs = {args.nub_name: args.nub_run}
    if args.wbase_run:
        runs["wbase"] = Path(args.wbase_run)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"timing_diagnosis{args.tag}.json"
    # Keep the results of a test that is not run this time.
    out = json.loads(out_file.read_text()) if out_file.exists() else {}
    if "a" in args.tests:
        out["test_a"] = {**run_test_a(args, gt, runs, data, fits_dir, t_start),
                         "config": {k: str(v) for k, v in vars(args).items()}}
    if "b" in args.tests:
        out["test_b"] = {**run_test_b(args, gt, runs, t_start), "config": {k: str(v) for k, v in vars(args).items()}}
    out_file.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_file}")
    print(f"total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
