"""Validation split by demo, and the stats.json file that stores it with the fitted scales."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np


def val_demos(n_demos, val_ratio=0.02, seed=42):
    """Pick validation demos with the Diffusion Policy rule (get_val_mask).

    Args:
        n_demos (int): Number of demos.
        val_ratio (float): Validation fraction.
        seed (int): RNG seed.

    Returns:
        np.ndarray: Sorted validation demo indices, shape (n_val,).
    """
    n_val = min(max(1, round(n_demos * val_ratio)), n_demos - 1)
    return np.sort(np.random.default_rng(seed=seed).choice(n_demos, size=n_val, replace=False))


def save_stats(path, stats, val):
    """Write the scales and the validation demos as JSON.

    Args:
        path (str): Output file, e.g. checkpoints/<run>/stats.json.
        stats (NamedTuple): Scales fitted on the training demos.
        val (np.ndarray): Validation demo indices.
    """
    d = {k: np.asarray(v).tolist() for k, v in stats._asdict().items() if v is not None}
    Path(path).write_text(json.dumps({"stats": d, "val_demos": [int(v) for v in val]}, indent=1))


def load_stats(path, cls):
    """Read scales and validation demos written by save_stats.

    Args:
        path (str): stats.json file.
        cls (type): Stats NamedTuple to build, e.g. NonUniformStats or ChunkStats.

    Returns:
        tuple: Stats of type cls (float32) and validation demo indices (np.ndarray).
    """
    d = json.loads(Path(path).read_text())
    stats = cls(**{k: jnp.asarray(v, jnp.float32) for k, v in d["stats"].items()})
    return stats, np.array(d["val_demos"])
