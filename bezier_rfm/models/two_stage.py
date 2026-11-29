"""Two-stage policy networks: PoseRFM (pose flow velocity) and TimingGripperNet (durations, gripper), plan.md 11."""

import jax
import jax.numpy as jnp
from flax import nnx

from bezier_rfm.models.velocity_mlp import posemb_sincos

# DP-T initialization: normal(0, 0.02) weights, zero biases.
_INIT = nnx.initializers.normal(0.02)


def _linear(a, b, rngs, bias=True):
    return nnx.Linear(a, b, use_bias=bias, kernel_init=_INIT, rngs=rngs)


class Block(nnx.Module):
    """Pre-RMSNorm encoder layer: self-attention with QK-RMSNorm, then SwiGLU; dropout on each branch."""

    def __init__(self, width, heads, hidden, dropout, rngs):
        """Build the layer.

        Args:
            width (int): Token width.
            heads (int): Attention heads.
            hidden (int): SwiGLU hidden width.
            dropout (float): Dropout rate of attention weights and residual branches.
            rngs (nnx.Rngs): Parameter and dropout keys.
        """
        self.heads = heads
        self.norm1, self.norm2 = nnx.RMSNorm(width, rngs=rngs), nnx.RMSNorm(width, rngs=rngs)
        self.qkv, self.out = _linear(width, 3 * width, rngs, False), _linear(width, width, rngs, False)
        # Per-head RMSNorm of queries and keys.
        self.q_norm = nnx.RMSNorm(width // heads, rngs=rngs)
        self.k_norm = nnx.RMSNorm(width // heads, rngs=rngs)
        self.w1, self.w3 = _linear(width, hidden, rngs, False), _linear(width, hidden, rngs, False)
        self.w2 = _linear(hidden, width, rngs, False)
        self.drops = nnx.List([nnx.Dropout(dropout, rngs=rngs) for _ in range(3)])

    def __call__(self, x):
        """Apply the layer.

        Args:
            x (jnp.ndarray): Tokens, shape (n, L, width).

        Returns:
            jnp.ndarray: Tokens, shape (n, L, width).
        """
        n, L, d = x.shape
        q, k, v = jnp.split(self.qkv(self.norm1(x)).reshape(n, L, 3, self.heads, d // self.heads), 3, axis=2)
        q, k, v = self.q_norm(q[:, :, 0]), self.k_norm(k[:, :, 0]), v[:, :, 0]
        # No mask: all tokens attend to one another.
        a = jax.nn.softmax(jnp.einsum("nqhd,nkhd->nhqk", q, k) / jnp.sqrt(d // self.heads), axis=-1)
        h = jnp.einsum("nhqk,nkhd->nqhd", self.drops[0](a), v).reshape(n, L, d)
        x = x + self.drops[1](self.out(h))
        h = self.norm2(x)
        return x + self.drops[2](self.w2(nnx.silu(self.w1(h)) * self.w3(h)))


class _Encoder(nnx.Module):
    """Shared conditioning projections, role embeddings and Block stack of both stages."""

    def __init__(self, n_tokens, obs_dim, start_dim, pose_dim, width, depth, heads, hidden, dropout, rngs):
        self.width = width
        self.obs_in, self.start_in = _linear(obs_dim, width, rngs), _linear(start_dim, width, rngs)
        self.knot_in, self.handle_in = _linear(pose_dim, width, rngs), _linear(pose_dim, width, rngs)
        self.role_emb = nnx.Param(_INIT(rngs.params(), (n_tokens, width)))
        self.layers = nnx.List([Block(width, heads, hidden, dropout, rngs) for _ in range(depth)])
        self.norm = nnx.RMSNorm(width, rngs=rngs)

    def pose_tokens(self, poses):
        # State order q_1..q_K, H_1..H_K -> token order q_1, H_1, ..., q_K, H_K.
        n, k2, _ = poses.shape
        k = k2 // 2
        tok = jnp.stack([self.knot_in(poses[:, :k]), self.handle_in(poses[:, k:])], 2)
        return tok.reshape(n, k2, self.width)

    def run(self, tokens):
        x = tokens + self.role_emb[...]
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class PoseRFM(_Encoder):
    """Stage 1 velocity network over 10 tokens: flow time, 2 observation frames, start state, 6 pose tokens."""

    def __init__(self, rngs, obs_dim=55, start_dim=15, pose_dim=12, k=3, width=256, depth=8, heads=4, hidden=688,
                 dropout=0.1):
        """Build the layers.

        Args:
            rngs (nnx.Rngs): Keys with streams params and dropout.
            obs_dim (int): Observation width per frame.
            start_dim (int): Start-state width.
            pose_dim (int): Pose-token input width.
            k (int): Number of segments.
            width (int): Token width.
            depth (int): Number of layers.
            heads (int): Attention heads.
            hidden (int): SwiGLU hidden width.
            dropout (float): Dropout rate.
        """
        super().__init__(4 + 2 * k, obs_dim, start_dim, pose_dim, width, depth, heads, hidden, dropout, rngs)
        self.k = k
        self.t_in = _linear(width, width, rngs)
        self.knot_head, self.handle_head = _linear(width, 6, rngs), _linear(width, 6, rngs)

    def __call__(self, poses, obs, start, t):
        """Predict the normalized flow velocity of every generated pose.

        Args:
            poses (jnp.ndarray): Pose features, q_1..q_K then H_1..H_K, shape (n, 2K, pose_dim).
            obs (jnp.ndarray): Normalized observations, shape (n, 2, obs_dim).
            start (jnp.ndarray): Normalized start state, shape (n, start_dim).
            t (jnp.ndarray): Flow times, shape (n,).

        Returns:
            jnp.ndarray: Velocities (v, w), q_1..q_K then H_1..H_K, shape (n, 2K, 6).
        """
        cond = [self.t_in(posemb_sincos(t, self.width))[:, None], self.obs_in(obs), self.start_in(start)[:, None]]
        x = self.run(jnp.concatenate(cond + [self.pose_tokens(poses)], 1))
        p = x[:, 4:].reshape(x.shape[0], self.k, 2, self.width)
        return jnp.concatenate([self.knot_head(p[:, :, 0]), self.handle_head(p[:, :, 1])], 1)


class TimingGripperNet(_Encoder):
    """Stage 2 network over 13 tokens: 2 observation frames, start state, 6 pose tokens, 4 learned queries."""

    def __init__(self, rngs, obs_dim=55, start_dim=15, pose_dim=12, k=3, n_grip=4, n_bins=256, width=256, depth=3,
                 heads=4, hidden=688, dropout=0.1):
        """Build the layers.

        Args:
            rngs (nnx.Rngs): Keys with streams params and dropout.
            obs_dim (int): Observation width per frame.
            start_dim (int): Start-state width.
            pose_dim (int): Pose-token input width.
            k (int): Number of segments.
            n_grip (int): Gripper samples per segment.
            n_bins (int): Bins of the duration distributions.
            width (int): Token width.
            depth (int): Number of layers.
            heads (int): Attention heads.
            hidden (int): SwiGLU hidden width.
            dropout (float): Dropout rate.
        """
        super().__init__(3 + 3 * k + 1, obs_dim, start_dim, pose_dim, width, depth, heads, hidden, dropout, rngs)
        self.k = k
        self.queries = nnx.Param(_INIT(rngs.params(), (k + 1, width)))
        self.dur_head, self.total_head = _linear(width, n_bins, rngs), _linear(width, n_bins, rngs)
        self.grip_head = _linear(width, n_grip, rngs)

    def __call__(self, poses, obs, start):
        """Predict duration logits, total-duration logits and gripper logits.

        Args:
            poses (jnp.ndarray): Pose features, q_1..q_K then H_1..H_K, shape (n, 2K, pose_dim).
            obs (jnp.ndarray): Normalized observations, shape (n, 2, obs_dim).
            start (jnp.ndarray): Normalized start state, shape (n, start_dim).

        Returns:
            tuple: log h logits (n, K, n_bins), log T logits (n, n_bins), gripper logits (n, K * n_grip).
        """
        n = poses.shape[0]
        q = jnp.broadcast_to(self.queries[...], (n,) + self.queries.shape)
        x = self.run(jnp.concatenate([self.obs_in(obs), self.start_in(start)[:, None], self.pose_tokens(poses), q], 1))
        qk, qt = x[:, -self.k - 1:-1], x[:, -1]
        return self.dur_head(qk), self.total_head(qt), self.grip_head(qk).reshape(n, -1)
