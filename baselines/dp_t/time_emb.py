"""DP-T time embedding of diffusion steps, and the ChunkTransformer variant that uses it (H51)."""

import math

import jax.numpy as jnp

from bezier_rfm.models.chunk_transformer import ChunkTransformer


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


class DPChunkTransformer(ChunkTransformer):
    """ChunkTransformer conditioned on DDPM diffusion steps through dp_time_emb instead of flow times."""

    def time_embedding(self, t):
        """Embed diffusion steps as DP-T's SinusoidalPosEmb.

        Args:
            t (jnp.ndarray): Diffusion steps, shape (n,).

        Returns:
            jnp.ndarray: Embeddings, shape (n, width).
        """
        return dp_time_emb(t, self.width)
