"""Shared layers: the Pi0 sine-cosine time embedding and the Diffusion Policy-style Transformer decoder layer."""

import jax.numpy as jnp
from flax import nnx

# DP-T initialization: normal(0, 0.02) weights, zero biases.
_INIT = nnx.initializers.normal(0.02)


def _linear(a, b, rngs):
    return nnx.Linear(a, b, kernel_init=_INIT, rngs=rngs)


class DecoderLayer(nnx.Module):
    """Pre-norm layer: self-attention, cross-attention to memory, feed-forward; dropout on each branch."""

    def __init__(self, width, heads, dropout, rngs):
        """Build the layer.

        Args:
            width (int): Token width.
            heads (int): Attention heads.
            dropout (float): Dropout rate of attention weights and residual branches.
            rngs (nnx.Rngs): Parameter and dropout keys.
        """
        mha = lambda: nnx.MultiHeadAttention(heads, width, dropout_rate=dropout, kernel_init=_INIT, decode=False,
                                             rngs=rngs)
        self.self_attn, self.cross_attn = mha(), mha()
        self.norms = nnx.List([nnx.LayerNorm(width, rngs=rngs) for _ in range(3)])
        self.ff1, self.ff2 = _linear(width, 4 * width, rngs), _linear(4 * width, width, rngs)
        self.drops = nnx.List([nnx.Dropout(dropout, rngs=rngs) for _ in range(4)])

    def __call__(self, x, mem, mask=None, mem_mask=None):
        """Apply the layer.

        Args:
            x (jnp.ndarray): Action tokens, shape (n, L, width).
            mem (jnp.ndarray): Conditioning tokens, shape (n, M, width).
            mask (jnp.ndarray): Self-attention mask, shape (n, 1, L, L); None attends in both directions.
            mem_mask (jnp.ndarray): Cross-attention mask, shape (n, 1, L, M); None attends to all memory tokens.

        Returns:
            jnp.ndarray: Action tokens, shape (n, L, width).
        """
        h = self.norms[0](x)
        x = x + self.drops[0](self.self_attn(h, h, h, mask=mask))
        x = x + self.drops[1](self.cross_attn(self.norms[1](x), mem, mem, mask=mem_mask))
        h = self.drops[2](nnx.gelu(self.ff1(self.norms[2](x))))
        return x + self.drops[3](self.ff2(h))


# Pi0-style time embedding, ported unchanged from the old xyz repo (xyz/models/velocity_mlp.py @ 52260ad, H11).
def posemb_sincos(t, dim, min_period=4e-3, max_period=4.0):
    """Embed scalar times as sine-cosine features, as in Pi0.

    Args:
        t (jnp.ndarray): Times, shape (n,).
        dim (int): Embedding width, even.
        min_period (float): Shortest period.
        max_period (float): Longest period.

    Returns:
        jnp.ndarray: Embeddings [sin, cos], shape (n, dim).
    """
    fraction = jnp.linspace(0.0, 1.0, dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    arg = t[:, None] * (2 * jnp.pi / period)
    return jnp.concatenate([jnp.sin(arg), jnp.cos(arg)], axis=-1)
