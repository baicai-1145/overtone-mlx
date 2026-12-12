"""Overtone inference model architectures (base 30.8M and small 18.7M)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import (
    AxialDiTBlock,
    FiLMResBlock2D,
    TimestepEmbedder,
    build_local_window_mask,
    build_rope_cache,
)
from .spectral import CubicSpectralTransform, rms_normalize


@dataclass
class BaseConfig:
    arch: str = "base"
    c1: int = 64
    c2: int = 128
    dim: int = 384
    depth: int = 8
    num_heads: int = 6
    ffn_dim: int = 1024
    t_emb_dim: int = 256
    in_channels: int = 4
    low_split_256: int = 96
    use_gate: bool = True
    time_window: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["time_window"] is not None:
            d["time_window"] = list(d["time_window"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BaseConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("time_window") is not None:
            d["time_window"] = tuple(d["time_window"])
        return cls(**d)


@dataclass
class SmallConfig:
    arch: str = "small"
    base_ch: int = 48
    dim: int = 320
    depth: int = 6
    num_heads: int = 5
    ffn_dim: int = 896
    t_emb_dim: int = 256
    in_channels: int = 4
    time_window: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["time_window"] is not None:
            d["time_window"] = list(d["time_window"])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SmallConfig":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("time_window") is not None:
            d["time_window"] = tuple(d["time_window"])
        return cls(**d)


class DualScaleConvAxialDiT(nn.Module):
    """2D Conv U-Net with a dual-scale (0-9 kHz / 9-24 kHz) Axial DiT bottleneck."""

    def __init__(self, cfg: BaseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c1, c2, d = cfg.c1, cfg.c2, cfg.dim
        self.low_split = cfg.low_split_256
        self.hi_bins = 256 - self.low_split
        self.n_low_tok = self.low_split // 2
        self.n_hi_tok = self.hi_bins // 8
        self.n_tok = self.n_low_tok + self.n_hi_tok

        self.t_embedder = TimestepEmbedder(cfg.t_emb_dim)

        self.stem = nn.Conv2d(cfg.in_channels * 2, c1, kernel_size=3, padding=1)
        self.enc1a = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)
        self.enc1b = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))

        self.enc2a = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)
        self.enc2b = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)

        self.down_low = nn.Conv2d(c2, d, kernel_size=(2, 3), stride=(2, 1), padding=(0, 1))
        self.down_hi = nn.Conv2d(c2, d, kernel_size=(8, 3), stride=(8, 1), padding=(0, 1))

        self.freq_pos = nn.Parameter(torch.randn(1, self.n_tok, 1, d) * 0.02)
        self.blocks = nn.ModuleList(
            [AxialDiTBlock(d, cfg.num_heads, cfg.ffn_dim, cfg.t_emb_dim) for _ in range(cfg.depth)]
        )
        self.bot_norm = nn.LayerNorm(d)

        self.up_low = nn.Conv2d(d, c2, kernel_size=3, padding=1)
        self.up_hi = nn.Conv2d(d, c2, kernel_size=3, padding=1)
        self.dec2a = FiLMResBlock2D(c2 * 2, c2, cfg.t_emb_dim)
        self.dec2b = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec1a = FiLMResBlock2D(c1 * 2, c1, cfg.t_emb_dim)
        self.dec1b = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, cfg.in_channels, kernel_size=3, padding=1)

        self.gate_head: nn.Conv2d | None = None
        if cfg.use_gate:
            self.gate_head = nn.Conv2d(c1, 2, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, T = x_t.shape
        t_emb = self.t_embedder(t)

        h = self.stem(torch.cat([x_t, y], dim=1))
        s1 = self.enc1b(self.enc1a(h, t_emb), t_emb)
        s2 = self.enc2b(self.enc2a(self.down1(s1), t_emb), t_emb)

        b_low = self.down_low(s2[:, :, : self.low_split, :])
        b_hi = self.down_hi(s2[:, :, self.low_split :, :])
        b = torch.cat([b_low, b_hi], dim=2)

        tokens = b.permute(0, 2, 3, 1) + self.freq_pos
        rope_t = build_rope_cache(T, self.cfg.dim // self.cfg.num_heads, x_t.device, tokens.dtype)
        time_mask = None
        if self.cfg.time_window is not None:
            time_mask = build_local_window_mask(T, self.cfg.time_window[0], self.cfg.time_window[1], x_t.device)

        for blk in self.blocks:
            tokens = blk(tokens, t_emb, rope_t, time_mask=time_mask)

        b = self.bot_norm(tokens).permute(0, 3, 1, 2)
        o_low = self.up_low(F.interpolate(b[:, :, : self.n_low_tok, :], scale_factor=(2, 1), mode="nearest"))
        o_hi = self.up_hi(F.interpolate(b[:, :, self.n_low_tok :, :], scale_factor=(8, 1), mode="nearest"))
        u2 = torch.cat([o_low, o_hi], dim=2)

        d2 = self.dec2b(self.dec2a(torch.cat([u2, s2], dim=1), t_emb), t_emb)
        u1 = self.up1(F.interpolate(d2, scale_factor=(4, 1), mode="nearest"))
        d1 = self.dec1b(self.dec1a(torch.cat([u1, s1], dim=1), t_emb), t_emb)

        h_out = F.silu(self.head_norm(d1))
        delta = self.head(h_out)
        if self.gate_head is not None:
            g = torch.sigmoid(self.gate_head(h_out))
            g4 = torch.stack([g[:, 0], g[:, 0], g[:, 1], g[:, 1]], dim=1)
            return g4 * y + delta
        return y + delta


class UniformConvAxialDiT(nn.Module):
    """Lightweight 2D Conv U-Net with a uniform 32-band Axial DiT bottleneck."""

    def __init__(self, cfg: SmallConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c1 = cfg.base_ch
        c2 = cfg.base_ch * 2
        c3 = cfg.base_ch * 4
        d = cfg.dim

        self.t_embedder = TimestepEmbedder(cfg.t_emb_dim)

        self.stem = nn.Conv2d(cfg.in_channels * 2, c1, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock2D(c1, c1, cfg.t_emb_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))

        self.enc2 = FiLMResBlock2D(c2, c2, cfg.t_emb_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1))

        self.enc3 = FiLMResBlock2D(c3, c3, cfg.t_emb_dim)
        self.down3 = nn.Conv2d(c3, d, kernel_size=(2, 3), stride=(2, 1), padding=(0, 1))

        self.freq_pos = nn.Parameter(torch.randn(1, 32, 1, d) * 0.02)
        self.blocks = nn.ModuleList(
            [AxialDiTBlock(d, cfg.num_heads, cfg.ffn_dim, cfg.t_emb_dim) for _ in range(cfg.depth)]
        )
        self.bot_norm = nn.LayerNorm(d)

        self.up3 = nn.Conv2d(d, c3, kernel_size=3, padding=1)
        self.dec3 = FiLMResBlock2D(c3 * 2, c3, cfg.t_emb_dim)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.dec2 = FiLMResBlock2D(c2 * 2, c2, cfg.t_emb_dim)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec1 = FiLMResBlock2D(c1 * 2, c1, cfg.t_emb_dim)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, cfg.in_channels, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        _, _, _, T = x_t.shape
        t_emb = self.t_embedder(t)

        h = self.stem(torch.cat([x_t, y], dim=1))
        s1 = self.enc1(h, t_emb)
        s2 = self.enc2(self.down1(s1), t_emb)
        s3 = self.enc3(self.down2(s2), t_emb)
        b = self.down3(s3)

        tokens = b.permute(0, 2, 3, 1) + self.freq_pos
        rope_t = build_rope_cache(T, self.cfg.dim // self.cfg.num_heads, x_t.device, tokens.dtype)
        time_mask = None
        if self.cfg.time_window is not None:
            time_mask = build_local_window_mask(T, self.cfg.time_window[0], self.cfg.time_window[1], x_t.device)

        for blk in self.blocks:
            tokens = blk(tokens, t_emb, rope_t, time_mask=time_mask)

        b = self.bot_norm(tokens).permute(0, 3, 1, 2)

        u3 = self.up3(F.interpolate(b, scale_factor=(2, 1), mode="nearest"))
        d3 = self.dec3(torch.cat([u3, s3], dim=1), t_emb)

        u2 = self.up2(F.interpolate(d3, scale_factor=(4, 1), mode="nearest"))
        d2 = self.dec2(torch.cat([u2, s2], dim=1), t_emb)

        u1 = self.up1(F.interpolate(d2, scale_factor=(4, 1), mode="nearest"))
        d1 = self.dec1(torch.cat([u1, s1], dim=1), t_emb)

        return y + self.head(F.silu(self.head_norm(d1)))


class OvertoneFlowModel(nn.Module):
    """Prior-shifted flow matching inference wrapper over CubicSpectralTransform."""

    def __init__(self, cfg: BaseConfig | SmallConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec = CubicSpectralTransform()
        if isinstance(cfg, BaseConfig):
            self.net: nn.Module = DualScaleConvAxialDiT(cfg)
        elif isinstance(cfg, SmallConfig):
            self.net = UniformConvAxialDiT(cfg)
        else:
            raise TypeError(f"Unsupported config type: {type(cfg)}")

    def sample_prior(self, y: torch.Tensor, seed: int | None = None) -> torch.Tensor:
        if seed is not None:
            gen = torch.Generator(device=y.device).manual_seed(seed)
            eps = torch.randn(y.shape, generator=gen, device=y.device, dtype=torch.float32)
        else:
            eps = torch.randn_like(y.float())
        return y.float() + self.spec.sigma_env * eps

    @torch.inference_mode()
    def enhance_spec(
        self,
        y: torch.Tensor,
        steps: int = 2,
        solver: str = "euler",
        seed: int | None = None,
    ) -> torch.Tensor:
        B = y.shape[0]
        y_f = y.float()
        x = self.sample_prior(y_f, seed=seed)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=y.device, dtype=torch.float32)

        for i in range(steps):
            t0 = ts[i]
            dt = ts[i + 1] - t0
            x1_0 = self.net(x.to(y.dtype), y, t0.expand(B)).float()
            if solver == "euler":
                if i == steps - 1:
                    x = x1_0
                else:
                    v0 = (x1_0 - x) / (1.0 - t0).clamp(min=1e-4)
                    x = x + dt * v0
            elif solver == "midpoint":
                v0 = (x1_0 - x) / (1.0 - t0).clamp(min=1e-4)
                t_mid = t0 + 0.5 * dt
                x_mid = x + 0.5 * dt * v0
                x1_mid = self.net(x_mid.to(y.dtype), y, t_mid.expand(B)).float()
                if i == steps - 1:
                    x = x1_mid
                else:
                    v_mid = (x1_mid - x_mid) / (1.0 - t_mid).clamp(min=1e-4)
                    x = x + dt * v_mid
            else:
                raise ValueError(f"Unknown solver: {solver!r} (expected 'euler' or 'midpoint')")
        return x

    @torch.inference_mode()
    def enhance_wav(
        self,
        wav: torch.Tensor,
        steps: int = 2,
        solver: str = "euler",
        seed: int | None = None,
    ) -> torch.Tensor:
        wav_norm, gain = rms_normalize(wav)
        y = self.spec.encode(wav_norm)
        x_hat = self.enhance_spec(y, steps=steps, solver=solver, seed=seed)
        out_norm = self.spec.decode(x_hat, length=wav.shape[-1])
        return out_norm / gain
