"""Local tau0 = 0 window fits: a fresh K-segment S-fit Bézier window at every 20 Hz anchor of a demo, with or without a
brake-and-hold tail (docs/tool_hang/local_tau0_fit_plan.md, docs/tool_hang/local_tau0_notail_mask_plan.md)."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from bezier_rfm.fitting import CONTROL_DT, bezier, gripper
from bezier_rfm.fitting.density import speed_weight
from bezier_rfm.fitting.fit import fit, initialize
from bezier_rfm.fitting.gripper import fit_grip_controls
from bezier_rfm.fitting.tail import brake_and_hold

MAX_STEPS = 20
GRIP_REG = 1e-3  # ridge weight per gripper control, toward the ramp at the control's time
TICKS = CONTROL_DT * np.arange(1, MAX_STEPS + 1)


def speed_clock(aug, c, h_min):
    """Return the cumulative S-fit clock of the augmented actions.

    Args:
        aug (np.ndarray): Augmented actions, shape (A, 7).
        c (float): Clock constant.
        h_min (float): Shortest segment, s.

    Returns:
        np.ndarray: Clock s at each row, shape (A,).
    """
    rate = np.minimum(speed_weight(aug), c / h_min) / c
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * CONTROL_DT)])


def load_demo(actions_path, start_path, name, c, k, h_min):
    """Build the rest-start actions with the shortest brake-and-hold tail that gives the last anchor K + 0.5 ticks.

    Args:
        actions_path (str): Raw absolute-action file.
        start_path (str): Rest-start file whose actions[0, :6] is the start pose.
        name (str): Demo name.
        c (float): Clock constant.
        k (int): Segments per window.
        h_min (float): Shortest segment, s.

    Returns:
        tuple: Augmented actions (A, 7), clock s (A,), raw length L, and the brake_and_hold info dict.
    """
    with h5py.File(actions_path, "r") as f:
        raw = f[f"data/{name}/actions"][:]
    with h5py.File(start_path, "r") as f:
        start = f[f"data/{name}/actions"][0]
    n_real = len(raw)
    full = np.concatenate([np.r_[start[:6], raw[0, 6]][None], raw])
    n_hold = 3 * k
    while True:
        aug, info = brake_and_hold(full, n_hold)
        s = speed_clock(aug, c, h_min)
        # The last anchor is row L - 2; its K-th tick must lie inside the tail.
        if s[-1] - s[n_real - 2] >= k + 0.5:
            return aug, s, n_real, info
        n_hold += 3


def pose_at(p, r, t_grid, t):
    """Interpolate a pose on the 20 Hz grid: linear in position, SLERP in rotation.

    Args:
        p (np.ndarray): Positions, shape (A, 3).
        r (np.ndarray): Rotations, shape (A, 3, 3).
        t_grid (np.ndarray): Row times, shape (A,).
        t (float): Query time, s.

    Returns:
        tuple: Position (3,) and rotation (3, 3).
    """
    j = int(np.searchsorted(t_grid, t - 1e-9, side="left"))
    if abs(t_grid[j] - t) <= 1e-9:
        return p[j], r[j]
    a = (t - t_grid[j - 1]) / CONTROL_DT
    rel = Rotation.from_matrix(r[j - 1].T @ r[j]).as_rotvec()
    return (1 - a) * p[j - 1] + a * p[j], r[j - 1] @ Rotation.from_rotvec(a * rel).as_matrix()


def fit_grip(t_idx, t_aug, tk, g_ramp, grip_reg):
    """Fit the gripper channel of one window and pack its T_P = 2K + 2 tokens.

    Args:
        t_idx (int): Anchor row of the augmented actions.
        t_aug (np.ndarray): Row times, shape (A,).
        tk (np.ndarray): Knot times from the anchor, shape (K + 1,).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        grip_reg (float): Ridge weight per control.

    Returns:
        np.ndarray: Gripper tokens, shape (T_P,).
    """
    t_now, h, fix_h0 = t_aug[t_idx], np.diff(tk), t_idx == 0
    # Row 0 is the synthetic rest pose, not a command; for t_idx > 0 the anchor row is a real command.
    lo = t_now + 1e-9 if fix_h0 else t_now - 1e-9
    g_rows = np.flatnonzero((t_aug >= lo) & (t_aug <= t_now + tk[-1] + 1e-9))
    # Prior: the ramp at each control's own time (knots at tk, handles a third into their segment, G_K past the end).
    t_ctrl = np.r_[tk, tk + np.r_[h, h[-1]] / 3.0] + t_now
    prior = np.interp(t_ctrl, t_aug[1:], g_ramp)
    g, big_g = fit_grip_controls(h, t_aug[g_rows] - t_now, g_ramp[g_rows - 1], fix_h0, prior, grip_reg)
    k = len(h)
    grip = np.zeros(2 * k + 2)
    grip[0], grip[1::2], grip[2::2] = 2 * g[0] - big_g[0], g, big_g[:k]
    return grip


def fit_window(t_idx, t_aug, s_aug, p_aug, r_aug, g_ramp, k, reg_weight, grip_reg):
    """Fit one tau0 = 0 window at anchor row t_idx and pack its T_P = 2K + 2 tokens.

    Args:
        t_idx (int): Anchor row of the augmented actions.
        t_aug (np.ndarray): Row times, shape (A,).
        s_aug (np.ndarray): Clock, shape (A,).
        p_aug (np.ndarray): Positions, shape (A, 3).
        r_aug (np.ndarray): Rotations, shape (A, 3, 3).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        k (int): Segments per window.
        reg_weight (float): Endpoint-acceleration penalty of fit.
        grip_reg (float): Ridge weight per gripper control.

    Returns:
        tuple: pos (T_P, 3), rot (T_P, 3, 3), grip (T_P,), tau (T_P,), h (K,), fit diagnostics dict.
    """
    t_now = t_aug[t_idx]
    # tk[0] is set directly: np.interp at an exact sample can return the end of the interval before it.
    tk = np.r_[0.0, np.interp(s_aug[t_idx] + np.arange(1, k + 1), s_aug, t_aug) - t_now]
    h = np.diff(tk)
    t_end = t_now + tk[-1]
    j_end = int(np.searchsorted(t_aug, t_end - 1e-9, side="left"))
    assert j_end < len(t_aug), f"anchor {t_idx}: window end {t_end:.3f} s is past the tail"
    rows = np.flatnonzero((t_aug > t_now + 1e-9) & (t_aug < t_end - 1e-9))
    t_loc = t_aug[rows] - t_now
    fix_h0 = t_idx == 0

    c0 = initialize(p_aug[t_idx:j_end + 1], r_aug[t_idx:j_end + 1], [], h, (k,), 0.0)
    # initialize puts q_K on row j_end; the window ends between two rows, and fit holds q_0 and q_K fixed.
    c0.q_pos[-1], c0.q_rot[-1] = pose_at(p_aug, r_aug, t_aug, t_end)
    c, diag = fit(c0, h, t_loc, p_aug[rows], r_aug[rows], len(rows) + 2, fix_h0=fix_h0, reg_weight=reg_weight)

    # Incoming handle H2[-1]: reflection of H1[0] across q[0]; Exp(-Log(A)) = A^T, so R = q H^T q.
    h2_pos = 2 * c.q_pos[0] - c.h_pos[0]
    h2_rot = c.q_rot[0] @ c.h_rot[0].T @ c.q_rot[0]
    t_p = 2 * k + 2
    pos, rot, tau = np.zeros((t_p, 3)), np.zeros((t_p, 3, 3)), np.zeros(t_p)
    pos[0], rot[0], tau[0] = h2_pos, h2_rot, -h[0] / 3.0
    pos[1::2], rot[1::2], tau[1::2] = c.q_pos, c.q_rot, tk
    pos[2::2], rot[2::2], tau[2::2] = c.h_pos[:k], c.h_rot[:k], tk[:-1] + h / 3.0
    return pos, rot, fit_grip(t_idx, t_aug, tk, g_ramp, grip_reg), tau, h, diag


@jax.jit
def _decode_poses(pos, rot, h, t):
    # Dummy H1[K] = q[K]: it shapes only segment K - 1, which is never executed since M < K.
    knots, handles = np.arange(1, pos.shape[1], 2), np.arange(2, pos.shape[1], 2)

    def one(p, r, hh, tt):
        c = bezier.Controls(p[knots], r[knots], jnp.concatenate([p[handles], p[-1:]]), jnp.concatenate([r[handles], r[-1:]]))
        return bezier.decode(c, hh, tt)

    return jax.vmap(one)(pos, rot, h, t)


def decode_windows(pos, rot, grip, tau, m, batch=256):
    """Decode packed windows at the MAX_STEPS ticks 0.05 .. 1.0 s after their anchor.

    Args:
        pos (np.ndarray): Token positions, shape (N, T_P, 3).
        rot (np.ndarray): Token rotations, shape (N, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (N, T_P).
        tau (np.ndarray): Token times in s, shape (N, T_P).
        m (int): Executed segments per window.
        batch (int): Windows per jitted call.

    Returns:
        tuple: Positions (N, MAX_STEPS, 3), rotations (N, MAX_STEPS, 3, 3), gripper (N, MAX_STEPS), n_plan (N,).
    """
    knots, handles = np.arange(1, pos.shape[1], 2), np.arange(2, pos.shape[1], 2)
    h = np.diff(tau[:, knots], axis=1)
    t_exec = h[:, :m].sum(1)
    n_plan = np.clip(np.floor(t_exec / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
    # Ticks past the executed segments are clipped to t_exec; callers use only ticks 1 .. n_plan.
    t = np.minimum(TICKS[None], t_exec[:, None])
    n = len(pos)
    # Pad to a fixed batch so that one compiled shape serves every demo.
    pad = -n % batch
    padded = [np.concatenate([a, np.repeat(a[-1:], pad, axis=0)]) for a in (pos, rot, h, t)]
    out_p, out_r = [], []
    for i in range(0, n + pad, batch):
        p_hat, r_hat = _decode_poses(*(a[i:i + batch] for a in padded))
        out_p.append(np.asarray(p_hat))
        out_r.append(np.asarray(r_hat))
    g_hat = np.stack([gripper.decode(g[knots], np.r_[g[handles], g[-1]], hh, tt) for g, hh, tt in zip(grip, h, t)])
    return np.concatenate(out_p)[:n], np.concatenate(out_r)[:n], g_hat, n_plan


def window_errors(dec, n_plan, aug, n_real):
    """Compare decoded ticks 1 .. n_plan with the commanded rows, real rows only.

    Args:
        dec (tuple): Positions (N, MAX_STEPS, 3), rotations (N, MAX_STEPS, 3, 3), gripper (N, MAX_STEPS).
        n_plan (np.ndarray): Executed steps per window, shape (N,).
        aug (np.ndarray): Augmented actions, shape (A, 7).
        n_real (int): Raw length L; real commands are rows 1 .. L.

    Returns:
        tuple: Position error (m), rotation error (rad), gripper agreement (bool), all (N, MAX_STEPS), and the valid mask (N, MAX_STEPS).
    """
    p_hat, r_hat, g_hat = dec
    n = len(n_plan)
    step = np.arange(1, MAX_STEPS + 1)
    row = np.arange(n)[:, None] + step[None]
    valid = (step[None] <= n_plan[:, None]) & (row <= n_real)
    row = np.minimum(row, len(aug) - 1)
    r_tgt = Rotation.from_rotvec(aug[row.ravel(), 3:6]).as_matrix().reshape(n, MAX_STEPS, 3, 3)
    pos_err = np.linalg.norm(p_hat - aug[row, :3], axis=-1)
    rot_err = Rotation.from_matrix((np.swapaxes(r_hat, -1, -2) @ r_tgt).reshape(-1, 3, 3)).magnitude().reshape(n, MAX_STEPS)
    agree = np.where(g_hat > 0.0, 1.0, -1.0) == aug[row, 6]
    return pos_err, rot_err, agree, valid


def load_demo_notail(actions_path, start_path, name, c, h_min):
    """Build the rest-start actions without a tail and their S-fit clock.

    Args:
        actions_path (str): Raw absolute-action file.
        start_path (str): Rest-start file whose actions[0, :6] is the start pose.
        name (str): Demo name.
        c (float): Clock constant.
        h_min (float): Shortest segment, s.

    Returns:
        tuple: Actions (L + 1, 7), clock s (L + 1,), raw length L.
    """
    with h5py.File(actions_path, "r") as f:
        raw = f[f"data/{name}/actions"][:]
    with h5py.File(start_path, "r") as f:
        start = f[f"data/{name}/actions"][0]
    full = np.concatenate([np.r_[start[:6], raw[0, 6]][None], raw])
    return full, speed_clock(full, c, h_min), len(raw)


def fit_grip_notail(t_idx, t_all, tk, g_ramp, grip_reg):
    """Fit the gripper controls of one window, including the end handle G[k_valid].

    Args:
        t_idx (int): Anchor row.
        t_all (np.ndarray): Row times, shape (A,).
        tk (np.ndarray): Knot times from the anchor, shape (k_valid + 1,).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        grip_reg (float): Ridge weight per control.

    Returns:
        tuple: Knot values g, shape (k_valid + 1,), and handles G, shape (k_valid + 1,).
    """
    t_now, h, fix_h0 = t_all[t_idx], np.diff(tk), t_idx == 0
    # Same rows and prior as fit_grip.
    lo = t_now + 1e-9 if fix_h0 else t_now - 1e-9
    g_rows = np.flatnonzero((t_all >= lo) & (t_all <= t_now + tk[-1] + 1e-9))
    t_ctrl = np.r_[tk, tk + np.r_[h, h[-1]] / 3.0] + t_now
    prior = np.interp(t_ctrl, t_all[1:], g_ramp)
    return fit_grip_controls(h, t_all[g_rows] - t_now, g_ramp[g_rows - 1], fix_h0, prior, grip_reg)


def fit_window_notail(t_idx, k_valid, t_all, s, p, r, g_ramp, k, reg_weight, grip_reg):
    """Fit one tau0 = 0 window with k_valid segments and pack it into T_P = 2K + 2 tokens with a valid mask.

    Args:
        t_idx (int): Anchor row.
        k_valid (int): Real segments in the window, 1 .. K.
        t_all (np.ndarray): Row times, shape (A,).
        s (np.ndarray): Clock, shape (A,).
        p (np.ndarray): Positions, shape (A, 3).
        r (np.ndarray): Rotations, shape (A, 3, 3).
        g_ramp (np.ndarray): Gripper ramp of rows 1 .. A - 1, shape (A - 1,).
        k (int): Segments per window K.
        reg_weight (float): Endpoint-acceleration penalty of fit.
        grip_reg (float): Ridge weight per gripper control.

    Returns:
        tuple: pos (T_P, 3), rot (T_P, 3, 3), grip (T_P,), tau (T_P,), h (K,), valid mask (T_P,), fit diagnostics dict.
    """
    t_now = t_all[t_idx]
    tk = np.r_[0.0, np.interp(s[t_idx] + np.arange(1, k_valid + 1), s, t_all) - t_now]
    h = np.diff(tk)
    t_end = t_now + tk[-1]
    j_end = int(np.searchsorted(t_all, t_end - 1e-9, side="left"))
    rows = np.flatnonzero((t_all > t_now + 1e-9) & (t_all < t_end - 1e-9))
    fix_h0 = t_idx == 0

    c0 = initialize(p[t_idx:j_end + 1], r[t_idx:j_end + 1], [], h, (k_valid,), 0.0)
    c0.q_pos[-1], c0.q_rot[-1] = pose_at(p, r, t_all, t_end)
    c, diag = fit(c0, h, t_all[rows] - t_now, p[rows], r[rows], len(rows) + 2, fix_h0=fix_h0, reg_weight=reg_weight)
    g, big_g = fit_grip_notail(t_idx, t_all, tk, g_ramp, grip_reg)

    t_p = 2 * k + 2
    # A full window drops H1[K]; a partial window keeps H1[k_valid], timed with h[k_valid] := h[k_valid - 1] (rho = 1).
    n_h = k if k_valid == k else k_valid + 1
    n_valid = 2 * n_h + 2 if k_valid == k else 2 * n_h + 1
    # Masked suffix slots repeat q[k_valid] and its time, so every value stays finite.
    pos, rot = np.repeat(c.q_pos[-1:], t_p, 0), np.repeat(c.q_rot[-1:], t_p, 0)
    grip, tau = np.full(t_p, g[-1]), np.full(t_p, tk[-1])
    # Incoming handle H2[-1]: reflection of H1[0] across q[0]; Exp(-Log(A)) = A^T, so R = q H^T q.
    pos[0], rot[0] = 2 * c.q_pos[0] - c.h_pos[0], c.q_rot[0] @ c.h_rot[0].T @ c.q_rot[0]
    grip[0], tau[0] = 2 * g[0] - big_g[0], -h[0] / 3.0
    knots, handles = slice(1, 2 * k_valid + 2, 2), slice(2, 2 * n_h + 1, 2)
    pos[knots], rot[knots], grip[knots], tau[knots] = c.q_pos, c.q_rot, g, tk
    pos[handles], rot[handles], grip[handles] = c.h_pos[:n_h], c.h_rot[:n_h], big_g[:n_h]
    tau[handles] = tk[:n_h] + np.r_[h, h[-1]][:n_h] / 3.0
    h_out = np.zeros(k)
    h_out[:k_valid] = h
    return pos, rot, grip, tau, h_out, np.arange(t_p) < n_valid, diag


def decode_notail(pos, rot, grip, tau, k_valid, m):
    """Decode packed windows, partial ones included, at the MAX_STEPS ticks after their anchor.

    Args:
        pos (np.ndarray): Token positions, shape (N, T_P, 3).
        rot (np.ndarray): Token rotations, shape (N, T_P, 3, 3).
        grip (np.ndarray): Gripper tokens, shape (N, T_P).
        tau (np.ndarray): Token times in s, shape (N, T_P).
        k_valid (np.ndarray): Real segments per window, shape (N,).
        m (int): Executed segments per window.

    Returns:
        tuple: Positions (N, MAX_STEPS, 3), rotations (N, MAX_STEPS, 3, 3), gripper (N, MAX_STEPS), n_plan (N,).
    """
    knots = np.arange(1, tau.shape[1], 2)
    k = len(knots) - 1
    h = np.diff(tau[:, knots], axis=1)
    seg = np.arange(k)[None]
    # Decode only: h[k_valid:] := h[k_valid - 1] gives rho = 1 at q[k_valid], so the fitted H1[k_valid] decodes exactly.
    h_dec = np.where(seg < k_valid[:, None], h, h[np.arange(len(h)), k_valid - 1][:, None])
    tau_dec = tau.copy()
    tau_dec[:, knots] = np.c_[np.zeros(len(h)), np.cumsum(h_dec, axis=1)]
    p_hat, r_hat, g_hat, n_plan = decode_windows(pos, rot, grip, tau_dec, m)
    # Ticks past the real segments decode dummy controls; cut n_plan at min(m, k_valid).
    t_exec = (h_dec * (seg < np.minimum(m, k_valid)[:, None])).sum(1)
    n_real_plan = np.clip(np.floor(t_exec / CONTROL_DT + 1e-6).astype(int), 1, MAX_STEPS)
    return p_hat, r_hat, g_hat, np.minimum(n_plan, n_real_plan)
