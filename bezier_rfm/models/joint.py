"""Joint RFM networks: H41 JointRFM (docs/h41_architecture.md) and H45 SegmentRFM (docs/h45_architecture.md)."""

import jax
import jax.numpy as jnp
from flax import nnx

from bezier_rfm.models.transformer import _INIT, DecoderLayer, _linear
from bezier_rfm.models.velocity_mlp import posemb_sincos


class ScalarEmbed(nnx.Module):
    """Embed scalars with sine-cosine features, then Linear, Mish, Linear."""

    def __init__(self, width, rngs, min_period=0.05, max_period=20.0):
        """Build the layers.

        Args:
            width (int): Output width.
            rngs (nnx.Rngs): Parameter keys.
            min_period (float): Shortest sine-cosine period.
            max_period (float): Longest sine-cosine period.
        """
        self.width, self.min_period, self.max_period = width, min_period, max_period
        self.l1, self.l2 = _linear(width, width, rngs), _linear(width, width, rngs)

    def __call__(self, x):
        """Embed scalars.

        Args:
            x (jnp.ndarray): Scalars, shape (...).

        Returns:
            jnp.ndarray: Embeddings, shape (..., width).
        """
        e = posemb_sincos(x.reshape(-1), self.width, self.min_period, self.max_period)
        return self.l2(jax.nn.mish(self.l1(e))).reshape(x.shape + (self.width,))


class JointRFM(nnx.Module):
    """Velocity network: 15 decoder tokens (q, H, g, G per knot, d per segment), cross-attention to 5 memory tokens."""

    def __init__(self, rngs, obs_dim=55, start_dim=15, pose_dim=12, k=3, width=256, depth=8, heads=4, dropout=0.3):
        """Build the layers.

        Args:
            rngs (nnx.Rngs): Keys with streams params and dropout.
            obs_dim (int): Observation width per frame.
            start_dim (int): Pose start-state width.
            pose_dim (int): Pose-token input width.
            k (int): Number of segments.
            width (int): Token width.
            depth (int): Number of decoder layers.
            heads (int): Attention heads.
            dropout (float): Dropout rate.
        """
        self.k, self.width = k, width
        self.knot_in, self.handle_in = _linear(pose_dim, width, rngs), _linear(pose_dim, width, rngs)
        self.e_h, self.e_g = ScalarEmbed(width, rngs), ScalarEmbed(width, rngs)
        self.couple = _linear(2 * width, width, rngs)
        self.obs_in, self.start_in = _linear(obs_dim, width, rngs), _linear(start_dim, width, rngs)
        self.start_grip_in = _linear(2, width, rngs)
        self.pos_emb = nnx.Param(_INIT(rngs.params(), (5 * k, width)))
        self.cond_pos_emb = nnx.Param(_INIT(rngs.params(), (5, width)))
        # DP-T condition encoder for n_cond_layers = 0: Linear, Mish, Linear.
        self.cond1, self.cond2 = _linear(width, 4 * width, rngs), _linear(4 * width, width, rngs)
        self.layers = nnx.List([DecoderLayer(width, heads, dropout, rngs) for _ in range(depth)])
        self.norm = nnx.LayerNorm(width, rngs=rngs)
        self.knot_head, self.handle_head = _linear(width, 6, rngs), _linear(width, 6, rngs)
        self.g_head, self.big_g_head, self.dur_head = (_linear(width, 1, rngs) for _ in range(3))

    def __call__(self, poses, y, g, big_g, obs, start, start_grip, t):
        """Predict the normalized flow velocity of every generated variable.

        Args:
            poses (jnp.ndarray): Pose features, q_1..q_K then H_1..H_K, shape (n, 2K, pose_dim).
            y (jnp.ndarray): Normalized log-durations, shape (n, K).
            g (jnp.ndarray): Gripper knot values g_1..g_K, shape (n, K).
            big_g (jnp.ndarray): Gripper handles G_1..G_K, shape (n, K).
            obs (jnp.ndarray): Normalized observations, shape (n, 2, obs_dim).
            start (jnp.ndarray): Normalized pose start state, shape (n, start_dim).
            start_grip (jnp.ndarray): g_0 and scaled gripper start slope, shape (n, 2).
            t (jnp.ndarray): Flow times, shape (n,).

        Returns:
            tuple: Pose velocities (n, 2K, 6), then y, g and G velocities, each (n, K).
        """
        k = self.k
        e_y = self.e_h(y)
        # Knot k sees its incoming and outgoing durations; after the last knot, y_{K+1} := y_K.
        c = self.couple(jnp.concatenate([e_y, jnp.concatenate([e_y[:, 1:], e_y[:, -1:]], 1)], -1))
        x = jnp.concatenate([self.knot_in(poses[:, :k]) + c, self.handle_in(poses[:, k:]) + c, self.e_g(g) + c,
                             self.e_g(big_g) + c, e_y], 1) + self.pos_emb[...]
        mem = jnp.concatenate([posemb_sincos(t, self.width)[:, None], self.obs_in(obs), self.start_in(start)[:, None],
                               self.start_grip_in(start_grip)[:, None]], 1)
        mem = self.cond2(jax.nn.mish(self.cond1(mem + self.cond_pos_emb[...])))
        for layer in self.layers:
            x = layer(x, mem)
        x = self.norm(x)
        poses_out = jnp.concatenate([self.knot_head(x[:, :k]), self.handle_head(x[:, k:2 * k])], 1)
        return (poses_out, self.dur_head(x[:, 4 * k:])[..., 0], self.g_head(x[:, 2 * k:3 * k])[..., 0],
                self.big_g_head(x[:, 3 * k:4 * k])[..., 0])


class SegmentRFM(nnx.Module):
    """H45 velocity network: one token per segment, causal self-attention, FiLM on t (or (t, y_k, dy_k)), cross-attention to 4 memory tokens."""

    def __init__(self, rngs, obs_dim=55, start_dim=19, seg_dim=19, out_dim=15, k=3, width=256, depth=8, heads=4,
                 dropout=0.3, c_dim=64, causal=True, film_y=False):
        """Build the layers.

        Args:
            rngs (nnx.Rngs): Keys with streams params and dropout.
            obs_dim (int): Observation width per frame.
            start_dim (int): Start-token width.
            seg_dim (int): Segment-token input width.
            out_dim (int): Segment-token output width.
            k (int): Number of segments.
            width (int): Token width.
            depth (int): Number of decoder layers.
            heads (int): Attention heads.
            dropout (float): Dropout rate.
            c_dim (int): FiLM condition width.
            causal (bool): Segment k attends only to segments 1..k.
            film_y (bool): FiLM also sees (y_k, dy_k) per segment (H45/H46 runs); else flow time only.
        """
        self.width, self.causal, self.film_y = width, causal, film_y
        self.seg_in = _linear(seg_dim, width, rngs)
        self.obs_in, self.start_in = _linear(obs_dim, width, rngs), _linear(start_dim, width, rngs)
        self.pos_emb = nnx.Param(_INIT(rngs.params(), (k, width)))
        self.cond_pos_emb = nnx.Param(_INIT(rngs.params(), (4, width)))
        # DP-T condition encoder for n_cond_layers = 0: Linear, Mish, Linear.
        self.cond1, self.cond2 = _linear(width, 4 * width, rngs), _linear(4 * width, width, rngs)
        # FiLM condition from posemb(t), plus [y_k, dy_k] per segment if film_y; shared by all layers.
        self.film1, self.film2 = _linear(width + 2 * film_y, 128, rngs), _linear(128, c_dim, rngs)
        self.layers = nnx.List([DecoderLayer(width, heads, dropout, rngs, c_dim=c_dim) for _ in range(depth)])
        self.norm = nnx.LayerNorm(width, rngs=rngs)
        self.seg_head = _linear(width, out_dim, rngs)

    def __call__(self, seg, y, dy, obs, start, t):
        """Predict the normalized flow velocity of every segment.

        Args:
            seg (jnp.ndarray): Segment features, shape (n, K, seg_dim).
            y (jnp.ndarray): Normalized log-durations, shape (n, K); used only if film_y.
            dy (jnp.ndarray): Backward differences of y (dy_1 = 0), shape (n, K); used only if film_y.
            obs (jnp.ndarray): Normalized observations, shape (n, 2, obs_dim).
            start (jnp.ndarray): Normalized start token, shape (n, start_dim).
            t (jnp.ndarray): Flow times, shape (n,).

        Returns:
            jnp.ndarray: Normalized velocities, shape (n, K, out_dim).
        """
        n, k = y.shape
        e_t = posemb_sincos(t, self.width)
        mem = jnp.concatenate([e_t[:, None], self.obs_in(obs), self.start_in(start)[:, None]], 1)
        mem = self.cond2(jax.nn.mish(self.cond1(mem + self.cond_pos_emb[...])))
        if self.film_y:
            c = jnp.concatenate([jnp.broadcast_to(e_t[:, None], (n, k, self.width)), y[..., None], dy[..., None]], -1)
        else:
            c = e_t[:, None]  # (n, 1, width), broadcast over the segments in DecoderLayer
        c = self.film2(jax.nn.silu(self.film1(c)))
        mask = nnx.make_causal_mask(jnp.ones((n, k))) if self.causal else None
        x = self.seg_in(seg) + self.pos_emb[...]
        for layer in self.layers:
            x = layer(x, mem, c, mask)
        return self.seg_head(self.norm(x))
