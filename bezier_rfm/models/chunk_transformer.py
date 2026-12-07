"""H50 ChunkTransformer: the DP-T backbone over T_p = 10 action tokens, with DP-T causal and memory masks."""

import math

import jax
import jax.numpy as jnp
from flax import nnx

from bezier_rfm.models.transformer import _INIT, DecoderLayer, _linear
from bezier_rfm.models.velocity_mlp import posemb_sincos


def dp_time_emb(k, dim):
    """Embed diffusion steps as DP-T's SinusoidalPosEmb.

    Args:
        k (jnp.ndarray): Diffusion steps, shape (n,).
        dim (int): Embedding width, even.

    Returns:
        jnp.ndarray: Embeddings [sin, cos], shape (n, dim).
    """
    half = dim // 2
    freq = jnp.exp(jnp.arange(half) * -(math.log(10000) / (half - 1)))
    arg = k[:, None] * freq[None]
    return jnp.concatenate([jnp.sin(arg), jnp.cos(arg)], -1)


class ChunkTransformer(nnx.Module):
    """Velocity network: 10-D action tokens in, 7-D tangent velocities out, conditioned on [t, obs_0, obs_1]."""

    def __init__(self, rngs, tok_in=10, tok_out=7, obs_dim=53, t_p=10, n_obs=2, width=256, depth=8, heads=4,
                 dropout=0.3, time_emb="sincos"):
        """Build the layers.

        Args:
            rngs (nnx.Rngs): Keys with streams params and dropout.
            tok_in (int): Action-token input width.
            tok_out (int): Action-token output width.
            obs_dim (int): Observation width per frame.
            t_p (int): Number of action tokens.
            n_obs (int): Observation frames.
            width (int): Token width.
            depth (int): Number of decoder layers.
            heads (int): Attention heads.
            dropout (float): Attention and residual dropout rate.
            time_emb (str): "sincos" (posemb_sincos of flow times) or "dp" (dp_time_emb of diffusion steps).
        """
        self.width, self.time_emb = width, time_emb
        self.act_in, self.obs_in = _linear(tok_in, width, rngs), _linear(obs_dim, width, rngs)
        self.pos_emb = nnx.Param(_INIT(rngs.params(), (t_p, width)))
        self.cond_pos_emb = nnx.Param(_INIT(rngs.params(), (1 + n_obs, width)))
        # DP-T condition encoder for n_cond_layers = 0: Linear, Mish, Linear.
        self.cond1, self.cond2 = _linear(width, 4 * width, rngs), _linear(4 * width, width, rngs)
        self.layers = nnx.List([DecoderLayer(width, heads, dropout, rngs) for _ in range(depth)])
        self.norm = nnx.LayerNorm(width, rngs=rngs)
        self.head = _linear(width, tok_out, rngs)

    def __call__(self, tok, obs, t):
        """Predict the tangent velocity of every action token.

        Args:
            tok (jnp.ndarray): Action tokens, shape (n, T_p, tok_in).
            obs (jnp.ndarray): Normalized observations, shape (n, n_obs, obs_dim).
            t (jnp.ndarray): Flow times, or diffusion steps for time_emb "dp", shape (n,).

        Returns:
            jnp.ndarray: Velocities [v_p, omega_body, v_g], shape (n, T_p, tok_out).
        """
        n_tok, n_mem = tok.shape[1], 1 + obs.shape[1]
        x = self.act_in(tok) + self.pos_emb[...]
        t_emb = dp_time_emb(t, self.width) if self.time_emb == "dp" else posemb_sincos(t, self.width)
        mem = jnp.concatenate([t_emb[:, None], self.obs_in(obs)], 1)
        mem = self.cond2(jax.nn.mish(self.cond1(mem + self.cond_pos_emb[...])))
        mask = jnp.tril(jnp.ones((n_tok, n_tok), bool))[None, None]
        # DP-T memory mask: token i attends to memory token s only if i >= s - 1 (s = 0 is the time token).
        mem_mask = (jnp.arange(n_tok)[:, None] >= jnp.arange(n_mem)[None] - 1)[None, None]
        for layer in self.layers:
            x = layer(x, mem, mask=mask, mem_mask=mem_mask)
        return self.head(self.norm(x))
