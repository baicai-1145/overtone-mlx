"""MLX transformer and channels-last convolution blocks for Overtone."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .kernels import ResidualConv, project, project_qkv, project_swiglu


class TimestepEmbedder(nn.Module):
    def __init__(self, out_dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        half = freq_dim // 2
        self._freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        self.mlp = nn.Sequential(nn.Linear(freq_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def __call__(self, t: mx.array) -> mx.array:
        args = (t[:, None] * 1000.0) * self._freqs
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        return self.mlp(emb.astype(self.mlp.layers[0].weight.dtype))


def build_local_window_mask(seq_len: int, past: int, future: int) -> mx.array:
    idx = mx.arange(seq_len)
    diff = idx[None, :] - idx[:, None]
    return (diff >= -past) & (diff <= future)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, use_rope: bool = False) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim, bias=False)

    def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
        batch, length, dim = x.shape
        q, k, v = project_qkv(x, self.qkv.weight, self.q_norm, self.k_norm, self.use_rope)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
        return self.proj(out.swapaxes(1, 2).reshape(batch, length, dim))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w3(project_swiglu(x, self.w12.weight))


def _modulate(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    if x.shape[0] == 1:
        return mx.fast.layer_norm(x, 1 + scale.reshape(-1), shift.reshape(-1), 1e-6)
    return mx.fast.layer_norm(x, None, None, 1e-6) * (1 + scale) + shift


class AxialDiTBlock(nn.Module):
    """Frequency attention, time attention with RoPE, then SwiGLU with AdaLN-Zero."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, t_emb_dim: int) -> None:
        super().__init__()
        self.attn_f = MultiHeadAttention(dim, num_heads)
        self.attn_t = MultiHeadAttention(dim, num_heads, use_rope=True)
        self.mlp = SwiGLUFFN(dim, ffn_dim)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, dim * 9))

    def __call__(self, x: mx.array, t_emb: mx.array, time_mask: mx.array | None) -> mx.array:
        batch, bands, frames, dim = x.shape
        mods = self.adaLN(t_emb).reshape(batch, 1, 1, 9 * dim)
        sh_f, sc_f, g_f, sh_t, sc_t, g_t, sh_m, sc_m, g_m = mx.split(mods, 9, axis=-1)

        h = _modulate(x, sh_f, sc_f).swapaxes(1, 2).reshape(-1, bands, dim)
        h = self.attn_f(h).reshape(batch, frames, bands, dim).swapaxes(1, 2)
        x = x + g_f * h
        h = _modulate(x, sh_t, sc_t).reshape(-1, frames, dim)
        x = x + g_t * self.attn_t(h, time_mask).reshape(x.shape)
        return x + g_m * self.mlp(_modulate(x, sh_m, sc_m))


class FiLMResBlock2D(nn.Module):
    """2D residual block with channel-group normalization and FiLM conditioning."""

    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch, pytorch_compatible=True)
        self.conv1 = ResidualConv(in_ch, out_ch)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch, pytorch_compatible=True)
        self.conv2 = ResidualConv(out_ch, out_ch)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_ch * 2))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def __call__(self, x: mx.array, t_emb: mx.array) -> mx.array:
        h = self.conv1.activated(x, self.norm1)
        film = mx.split(self.film(t_emb)[:, None, None, :], 2, axis=-1)
        if self.skip is not None:
            # On tiny feature maps MLX reduces a 1x1 convolution and a matrix
            # product in different orders. Keep the original rounding there.
            if x.shape[1] * x.shape[2] < 512:
                x = self.skip(x)
            else:
                x = project(x, self.skip.weight[:, 0, 0], self.skip.bias)
        return self.conv2.activated(h, self.norm2, film, x)
