"""MLX port of the Overtone models (base 30.8M and small 18.7M)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn

from .blocks import AxialDiTBlock, FiLMResBlock2D, TimestepEmbedder, build_local_window_mask
from .kernels import IOConv, expand_rows, group_silu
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


def _down(in_ch: int, out_ch: int, stride: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, (stride, 3), stride=(stride, 1), padding=(0, 1))


def _up(layer: nn.Conv2d, x: mx.array, factor: int, skip: mx.array | None = None) -> mx.array:
    if factor == 2:
        y = layer(mx.repeat(x, factor, axis=1))
        return y if skip is None else mx.concatenate([y, skip], axis=-1)
    # Nearest-neighbor expansion repeats rows. Filter each original row once
    # with all three kernel rows, then only the two boundary sums need neighbors.
    kernels = layer.weight.swapaxes(0, 1).reshape(-1, 1, 3, x.shape[-1])
    rows = mx.conv2d(x, kernels, padding=(0, 1))
    return expand_rows(rows, layer.bias, factor, skip)


class ConvAxialDiT(nn.Module):
    """Channels-last U-Net with a dual-scale (base) or uniform (small) bottleneck."""

    def __init__(self, cfg: BaseConfig | SmallConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, emb = cfg.dim, cfg.t_emb_dim
        self.t_embedder = TimestepEmbedder(emb)
        if isinstance(cfg, BaseConfig):
            c1, c2 = cfg.c1, cfg.c2
            self.low_split = cfg.low_split_256
            self.n_low_tok = self.low_split // 2
            bands = self.n_low_tok + (256 - self.low_split) // 8
            self.enc1a = FiLMResBlock2D(c1, c1, emb)
            self.enc1b = FiLMResBlock2D(c1, c1, emb)
            self.enc2a = FiLMResBlock2D(c2, c2, emb)
            self.enc2b = FiLMResBlock2D(c2, c2, emb)
            self.down_low = _down(c2, d, 2)
            self.down_hi = _down(c2, d, 8)
            self.up_low = nn.Conv2d(d, c2, 3, padding=1)
            self.up_hi = nn.Conv2d(d, c2, 3, padding=1)
            self.dec2a = FiLMResBlock2D(c2 * 2, c2, emb)
            self.dec2b = FiLMResBlock2D(c2, c2, emb)
            self.dec1a = FiLMResBlock2D(c1 * 2, c1, emb)
            self.dec1b = FiLMResBlock2D(c1, c1, emb)
            if cfg.use_gate:
                self.gate_head = nn.Conv2d(c1, 2, 3, padding=1)
        elif isinstance(cfg, SmallConfig):
            c1, c2, c3 = cfg.base_ch, cfg.base_ch * 2, cfg.base_ch * 4
            bands = 32
            self.enc1 = FiLMResBlock2D(c1, c1, emb)
            self.enc2 = FiLMResBlock2D(c2, c2, emb)
            self.enc3 = FiLMResBlock2D(c3, c3, emb)
            self.down2 = _down(c2, c3, 4)
            self.down3 = _down(c3, d, 2)
            self.up3 = nn.Conv2d(d, c3, 3, padding=1)
            self.dec3 = FiLMResBlock2D(c3 * 2, c3, emb)
            self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
            self.dec2 = FiLMResBlock2D(c2 * 2, c2, emb)
            self.dec1 = FiLMResBlock2D(c1 * 2, c1, emb)
        else:
            raise TypeError(f"Unsupported config type: {type(cfg)}")

        self.stem = IOConv(cfg.in_channels * 2, c1)
        self.down1 = _down(c1, c2, 4)
        self.freq_pos = mx.zeros((1, bands, 1, d))
        self.blocks = [AxialDiTBlock(d, cfg.num_heads, cfg.ffn_dim, emb) for _ in range(cfg.depth)]
        self.bot_norm = nn.LayerNorm(d)
        self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
        self.head_norm = nn.GroupNorm(8, c1, pytorch_compatible=True)
        self.head = IOConv(c1, cfg.in_channels)

    def _bottleneck(self, x: mx.array, t_emb: mx.array) -> mx.array:
        tokens = x + self.freq_pos
        mask = None
        if self.cfg.time_window is not None:
            mask = build_local_window_mask(x.shape[2], *self.cfg.time_window)
        for block in self.blocks:
            tokens = block(tokens, t_emb, mask)
        return self.bot_norm(tokens)

    def _dual_scale(self, h: mx.array, t: mx.array) -> mx.array:
        s1 = self.enc1b(self.enc1a(h, t), t)
        s2 = self.enc2b(self.enc2a(self.down1(s1), t), t)
        low = self.down_low(s2[:, : self.low_split])
        high = self.down_hi(s2[:, self.low_split :])
        b = self._bottleneck(mx.concatenate([low, high], axis=1), t)
        low = _up(self.up_low, b[:, : self.n_low_tok], 2)
        high = _up(self.up_hi, b[:, self.n_low_tok :], 8)
        u2 = mx.concatenate([low, high], axis=1)
        d2 = self.dec2b(self.dec2a(mx.concatenate([u2, s2], axis=-1), t), t)
        return self.dec1b(self.dec1a(_up(self.up1, d2, 4, s1), t), t)

    def _uniform(self, h: mx.array, t: mx.array) -> mx.array:
        s1 = self.enc1(h, t)
        s2 = self.enc2(self.down1(s1), t)
        s3 = self.enc3(self.down2(s2), t)
        b = self._bottleneck(self.down3(s3), t)
        d3 = self.dec3(_up(self.up3, b, 2, s3), t)
        d2 = self.dec2(_up(self.up2, d3, 4, s2), t)
        return self.dec1(_up(self.up1, d2, 4, s1), t)

    def __call__(self, x_t: mx.array, y: mx.array, t: mx.array) -> mx.array:
        t_emb = self.t_embedder(t)
        x = mx.concatenate([x_t, y], axis=1).transpose(0, 2, 3, 1)
        h = self.stem(x.astype(self.stem.weight.dtype))
        if isinstance(self.cfg, BaseConfig):
            h = self._dual_scale(h, t_emb)
        else:
            h = self._uniform(h, t_emb)
        h = group_silu(h, self.head_norm)
        if "gate_head" in self:
            weights = mx.concatenate([self.head.weight, self.gate_head.weight])
            bias = mx.concatenate([self.head.bias, self.gate_head.bias])
            output = mx.conv2d(h, weights, padding=1) + bias
            delta, gate = mx.split(output, [self.cfg.in_channels], axis=-1)
            gate = mx.sigmoid(gate).transpose(0, 3, 1, 2)
            y = y * mx.repeat(gate, 2, axis=1)
        else:
            delta = self.head(h)
        return y + delta.transpose(0, 3, 1, 2)


class OvertoneFlowModel:
    """Prior-shifted flow matching with float32 spectral and solver arithmetic."""

    def __init__(self, cfg: BaseConfig | SmallConfig) -> None:
        self.cfg = cfg
        self.spec = CubicSpectralTransform()
        self.net = ConvAxialDiT(cfg)
        self._predict = mx.compile(self.net)

    def sample_prior(self, y: mx.array, seed: int | None = None) -> mx.array:
        key = mx.random.key(seed) if seed is not None else None
        noise = mx.random.normal(y.shape, key=key)
        return y.astype(mx.float32) + self.spec.sigma_env * noise

    def enhance_spec(
        self,
        y: mx.array,
        steps: int = 2,
        solver: str = "euler",
        seed: int | None = None,
    ) -> mx.array:
        if steps < 1:
            raise ValueError("steps must be positive")
        if solver not in ("euler", "midpoint"):
            raise ValueError(f"Unknown solver {solver!r}")
        y = y.astype(mx.float32)
        x = self.sample_prior(y, seed=seed)
        for i in range(steps):
            t = mx.full((y.shape[0],), i / steps)
            prediction = self._predict(x, y, t)
            # dt / (1 - t) simplifies to 1 / remaining_steps on a uniform grid.
            remaining = steps - i
            if solver == "midpoint":
                mid = x + (prediction - x) * (0.5 / remaining)
                prediction = self._predict(mid, y, t + 0.5 / steps)
                x = prediction if remaining == 1 else x + (prediction - mid) / (remaining - 0.5)
            else:
                x = prediction if remaining == 1 else x + (prediction - x) / remaining
        return x

    def enhance_wav(
        self,
        wav: mx.array,
        steps: int = 2,
        solver: str = "euler",
        seed: int | None = None,
    ) -> mx.array:
        wav_norm, gain = rms_normalize(wav)
        y = self.spec.encode(wav_norm)
        x_hat = self.enhance_spec(y, steps=steps, solver=solver, seed=seed)
        return self.spec.decode(x_hat, length=wav.shape[-1]) / gain
