"""Low-dimensional observations of the RoboMimic Tool Hang demos."""

import h5py
import numpy as np

OBS_KEYS = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def load_obs(path, demo_ids):
    """Read the observations of the given demos.

    Args:
        path (str): RoboMimic HDF5 file.
        demo_ids (list): Demo indices.

    Returns:
        list: Per demo, observations (L, 53), float64.
    """
    with h5py.File(path, "r") as f:
        data = f["data"]
        return [np.concatenate([data[f"demo_{i}"]["obs"][k][()] for k in OBS_KEYS], 1).astype(np.float64) for i in demo_ids]
