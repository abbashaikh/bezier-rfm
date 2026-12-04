"""H48 SegmentUNet: the DP-C ConditionalUnet1D (as in SRFMP) over the K segment tokens (docs/unet_implementation_plan.md)."""

import jax
import jax.numpy as jnp
from flax import nnx

from bezier_rfm.models.velocity_mlp import posemb_sincos


class Conv1dBlock(nnx.Module):
    """Conv1d, GroupNorm, Mish."""

    def __init__(self, in_ch, out_ch, kernel_size, n_groups, rngs):
        """Build the layers.

        Args:
            in_ch (int): Input channels.
            out_ch (int): Output channels.
            kernel_size (int): Temporal kernel size.
            n_groups (int): GroupNorm groups.
            rngs (nnx.Rngs): Parameter keys.
        """
        self.conv = nnx.Conv(in_ch, out_ch, (kernel_size,), padding="SAME", rngs=rngs)
        # epsilon as in torch.nn.GroupNorm.
        self.norm = nnx.GroupNorm(out_ch, num_groups=n_groups, epsilon=1e-5, rngs=rngs)

    def __call__(self, x):
        """Apply the block.

        Args:
            x (jnp.ndarray): Input, shape (n, T, in_ch).

        Returns:
            jnp.ndarray: Output, shape (n, T, out_ch).
        """
        return jax.nn.mish(self.norm(self.conv(x)))


class ConditionalResidualBlock1D(nnx.Module):
    """Two Conv1dBlocks with FiLM (scale and bias) from the global condition between them, plus a residual path."""

    def __init__(self, in_ch, out_ch, cond_dim, kernel_size, n_groups, rngs):
        """Build the layers.

        Args:
            in_ch (int): Input channels.
            out_ch (int): Output channels.
            cond_dim (int): Global condition width.
            kernel_size (int): Temporal kernel size.
            n_groups (int): GroupNorm groups.
            rngs (nnx.Rngs): Parameter keys.
        """
        self.block1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups, rngs)
        self.block2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups, rngs)
        self.film = nnx.Linear(cond_dim, 2 * out_ch, rngs=rngs)
        self.residual = nnx.Conv(in_ch, out_ch, (1,), rngs=rngs) if in_ch != out_ch else None

    def __call__(self, x, cond):
        """Apply the block.

        Args:
            x (jnp.ndarray): Input, shape (n, T, in_ch).
            cond (jnp.ndarray): Global condition, shape (n, cond_dim).

        Returns:
            jnp.ndarray: Output, shape (n, T, out_ch).
        """
        # DP-C cond_predict_scale: the first half is the scale, the second half the bias.
        scale, bias = jnp.split(self.film(jax.nn.mish(cond))[:, None], 2, -1)
        h = self.block2(scale * self.block1(x) + bias)
        return h + (x if self.residual is None else self.residual(x))


class SegmentUNet(nnx.Module):
    """H48 velocity network: DP-C 1D U-Net over the K segments (zero-padded in time), FiLM on [t, obs, start]."""

    def __init__(self, rngs, obs_dim=55, start_dim=19, seg_dim=19, out_dim=15, k=3, n_obs=2, t_dim=256,
                 down_dims=(256, 512, 1024), kernel_size=5, n_groups=8):
        """Build the layers.

        Args:
            rngs (nnx.Rngs): Parameter keys.
            obs_dim (int): Observation width per frame.
            start_dim (int): Start-token width.
            seg_dim (int): Segment-token input width.
            out_dim (int): Segment-token output width.
            k (int): Number of segments.
            n_obs (int): Observation frames.
            t_dim (int): Flow-time embedding width.
            down_dims (tuple): Channels per U-Net level.
            kernel_size (int): Temporal kernel size.
            n_groups (int): GroupNorm groups.
        """
        self.t_dim = t_dim
        # Each level but the last halves T, so T is padded up to a multiple of 2^(levels - 1).
        f = 2 ** (len(down_dims) - 1)
        self.t_len = -(-k // f) * f
        self.t1, self.t2 = nnx.Linear(t_dim, 4 * t_dim, rngs=rngs), nnx.Linear(4 * t_dim, t_dim, rngs=rngs)
        res = lambda a, b: ConditionalResidualBlock1D(a, b, t_dim + n_obs * obs_dim + start_dim, kernel_size,
                                                      n_groups, rngs)
        io = list(zip((seg_dim, *down_dims[:-1]), down_dims))
        self.down = nnx.List([nnx.List([res(a, b), res(b, b)]) for a, b in io])
        # torch Conv1d(c, c, 3, 2, 1) and ConvTranspose1d(c, c, 4, 2, 1); the transpose pad is k - 1 - p.
        self.downsample = nnx.List([nnx.Conv(b, b, (3,), strides=(2,), padding=((1, 1),), rngs=rngs)
                                    for _, b in io[:-1]])
        self.mid = nnx.List([res(down_dims[-1], down_dims[-1]) for _ in range(2)])
        # As in DP-C, up level j concatenates the skip of down level L - 1 - j before upsampling; skip 0 is unused.
        self.up = nnx.List([nnx.List([res(2 * b, a), res(a, a)]) for a, b in reversed(io[1:])])
        self.upsample = nnx.List([nnx.ConvTranspose(a, a, (4,), strides=(2,), padding=((2, 2),), rngs=rngs)
                                  for a, _ in reversed(io[1:])])
        self.final_block = Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups, rngs)
        self.final_conv = nnx.Conv(down_dims[0], out_dim, (1,), rngs=rngs)

    def __call__(self, seg, y, dy, obs, start, t):
        """Predict the normalized flow velocity of every segment.

        Args:
            seg (jnp.ndarray): Segment features, shape (n, K, seg_dim).
            y (jnp.ndarray): Normalized log-durations, shape (n, K); unused (already in seg).
            dy (jnp.ndarray): Backward differences of y, shape (n, K); unused (already in seg).
            obs (jnp.ndarray): Normalized observations, shape (n, n_obs, obs_dim).
            start (jnp.ndarray): Normalized start token, shape (n, start_dim).
            t (jnp.ndarray): Flow times, shape (n,).

        Returns:
            jnp.ndarray: Normalized velocities, shape (n, K, out_dim).
        """
        n, k = seg.shape[:2]
        e_t = self.t2(jax.nn.mish(self.t1(posemb_sincos(t, self.t_dim))))
        cond = jnp.concatenate([e_t, obs.reshape(n, -1), start], -1)
        x = jnp.pad(seg, ((0, 0), (0, self.t_len - k), (0, 0)))
        skips = []
        for i, (r1, r2) in enumerate(self.down):
            x = r2(r1(x, cond), cond)
            skips.append(x)
            if i < len(self.downsample):
                x = self.downsample[i](x)
        for r in self.mid:
            x = r(x, cond)
        for (r1, r2), ups in zip(self.up, self.upsample):
            x = jnp.concatenate([x, skips.pop()], -1)
            x = ups(r2(r1(x, cond), cond))
        return self.final_conv(self.final_block(x))[:, :k]
