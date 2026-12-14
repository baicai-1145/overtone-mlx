"""48 kHz stereo Mid/Side cubic-compressed complex STFT in MLX."""

from __future__ import annotations

import math

import mlx.core as mx

SAMPLE_RATE = 48000
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_FREQ_FULL = N_FFT // 2 + 1
N_FREQ = 1024  # Drop Nyquist for power-of-two convolution strides.
SQRT2_INV = 1.0 / math.sqrt(2.0)


def rms_normalize(
    wav: mx.array,
    target_rms: float = 0.1,
    eps: float = 1e-4,
) -> tuple[mx.array, mx.array]:
    wav = wav.astype(mx.float32)
    rms = mx.sqrt(mx.mean(mx.square(wav), axis=(-2, -1), keepdims=True))
    gain = target_rms / mx.maximum(rms, eps)
    return wav * gain, gain


def build_sigma_envelope(
    n_freq: int = N_FREQ,
    sigma_low: float = 0.28,
    sigma_high: float = 0.08,
) -> mx.array:
    frac = mx.linspace(0.0, 1.0, n_freq)
    env = sigma_high + (sigma_low - sigma_high) * (1.0 - frac) ** 1.5
    return env.reshape(1, 1, n_freq, 1)


def _mid_side(wav: mx.array) -> mx.array:
    a, b = wav[:, 0], wav[:, 1]
    return mx.stack([a + b, a - b], axis=1) * SQRT2_INV


class CubicSpectralTransform:
    """Centered, periodic-Hann analysis and overlap-add synthesis in float32."""

    def __init__(
        self,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        win_length: int = WIN_LENGTH,
        eps: float = 1e-7,
    ) -> None:
        if n_fft != win_length or n_fft % (2 * hop_length):
            raise ValueError("Expected a full FFT window with an even number of hops")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.eps = eps
        self.window = mx.hanning(win_length + 1)[:-1]
        self.sigma_env = build_sigma_envelope(n_fft // 2)

    def encode(self, wav: mx.array) -> mx.array:
        """[B, 2, N] -> [B, 4, F, T] in M_real, M_imag, S_real, S_imag order."""
        if wav.ndim != 3 or wav.shape[1] != 2 or not wav.shape[-1]:
            raise ValueError(f"Expected nonempty stereo [B, 2, N], got {wav.shape}")
        batch, _, length = wav.shape
        half = self.n_fft // 2
        ms = _mid_side(wav.astype(mx.float32)).reshape(batch * 2, length)
        padded = mx.pad(ms, [(0, 0), (half, half)], mode="reflect")
        frames = mx.as_strided(
            padded,
            shape=(batch * 2, 1 + length // self.hop_length, self.n_fft),
            strides=(padded.shape[-1], self.hop_length, 1),
        )
        z = mx.fft.rfft(frames * self.window)[..., :half]
        z = z * (mx.abs(z) + self.eps) ** (-2.0 / 3.0)
        return mx.stack([z.real, z.imag], axis=1).reshape(batch, 4, -1, half).swapaxes(2, 3)

    def _overlap_add(self, frames: mx.array) -> mx.array:
        # Align the four contributions per hop by slicing, avoiding scatter-add.
        batch, count, size = frames.shape
        hops = size // self.hop_length
        parts = frames.reshape(batch, count, hops, self.hop_length)
        parts = mx.pad(parts, [(0, 0), (hops // 2 - 1, hops // 2), (0, 0), (0, 0)])
        total = sum(parts[:, hops - 1 - i : hops - 1 - i + count, i] for i in range(hops))
        return total.reshape(batch, -1)

    def decode(self, spec: mx.array, length: int | None = None) -> mx.array:
        """[B, 4, F, T] -> [B, 2, N], restoring the dropped Nyquist bin as zero."""
        batch, channels, bins, count = spec.shape
        if channels != 4 or bins != self.n_fft // 2:
            raise ValueError(f"Expected [B, 4, {self.n_fft // 2}, T], got {spec.shape}")
        if length is None:
            length = (count - 1) * self.hop_length
        z = mx.clip(spec.astype(mx.float32), -12.0, 12.0)
        z = z.swapaxes(2, 3).reshape(batch * 2, 2, count, bins)
        real, imag = z[:, 0], z[:, 1]
        stft = (real + 1j * imag) * (mx.square(real) + mx.square(imag))
        frames = mx.fft.irfft(stft, n=self.n_fft)
        signal = self._overlap_add(frames * self.window)
        weights = self._overlap_add(mx.broadcast_to(mx.square(self.window), (1, count, self.n_fft)))
        ms = signal[:, :length] / weights[:, :length]
        return _mid_side(ms.reshape(batch, 2, length))
