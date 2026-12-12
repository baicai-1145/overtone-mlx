"""Core Transformer and 2D Conv building blocks for Overtone models."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, out_dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype).view(1, 1, seq_len, half)
    sin = freqs.sin().to(dtype).view(1, 1, seq_len, half)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_local_window_mask(
    seq_len: int,
    past: int,
    future: int,
    device: torch.device,
) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(0) - idx.unsqueeze(1)
    mask = (diff >= -past) & (diff <= future)
    return mask.view(1, 1, seq_len, seq_len)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class MultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, use_rope: bool = False) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        if self.use_rope and rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class AxialDiTBlock(nn.Module):
    """Frequency attention -> time attention (1D RoPE) -> SwiGLU FFN with AdaLN-Zero."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, t_emb_dim: int) -> None:
        super().__init__()
        self.norm_f = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_f = MultiHeadAttention(dim, num_heads, use_rope=False)

        self.norm_t = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_t = MultiHeadAttention(dim, num_heads, use_rope=True)

        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLUFFN(dim, ffn_dim)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(t_emb_dim, dim * 9),
        )
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        rope_t: tuple[torch.Tensor, torch.Tensor],
        time_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, T, D = x.shape
        mods = self.adaLN(t_emb).view(B, 1, 1, 9, D).unbind(dim=3)
        sh_f, sc_f, g_f, sh_t, sc_t, g_t, sh_m, sc_m, g_m = mods

        h = modulate(self.norm_f(x), sh_f, sc_f)
        h_f = h.permute(0, 2, 1, 3).reshape(B * T, K, D)
        h_f = self.attn_f(h_f).view(B, T, K, D).permute(0, 2, 1, 3)
        x = x + g_f * h_f

        h = modulate(self.norm_t(x), sh_t, sc_t)
        h_t = h.reshape(B * K, T, D)
        h_t = self.attn_t(h_t, rope=rope_t, attn_mask=time_mask).view(B, K, T, D)
        x = x + g_t * h_t

        h = modulate(self.norm_mlp(x), sh_m, sc_m)
        x = x + g_m * self.mlp(h)
        return x


class FiLMResBlock2D(nn.Module):
    """2D residual block with GroupNorm, SiLU, and FiLM timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_ch * 2))
        nn.init.zeros_(self.film[1].weight)
        nn.init.zeros_(self.film[1].bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        sh, sc = self.film(t_emb).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + sc) + sh
        h = self.conv2(F.silu(h))
        return self.skip(x) + h
