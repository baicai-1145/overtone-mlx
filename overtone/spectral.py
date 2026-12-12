"""Invertible 48 kHz stereo Mid/Side cubic-compressed complex STFT."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

SAMPLE_RATE = 48000
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_FREQ_FULL = N_FFT // 2 + 1  # 1025
N_FREQ = 1024  # Drops Nyquist bin (24 kHz) for power-of-2 conv strides
SQRT2_INV = 1.0 / math.sqrt(2.0)


def rms_normalize(
    wav: torch.Tensor,
    target_rms: float = 0.1,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize stereo waveform to target RMS; divide by returned gain to restore scale."""
    rms = torch.sqrt(torch.mean(wav.float() ** 2, dim=(-2, -1), keepdim=True)).clamp(min=eps)
    gain = target_rms / rms
    return wav * gain, gain


def build_sigma_envelope(
    n_freq: int = N_FREQ,
    sigma_low: float = 0.28,
    sigma_high: float = 0.08,
) -> torch.Tensor:
    """Frequency-decaying prior noise envelope for complex STFT flow matching."""
    freqs = torch.linspace(0.0, SAMPLE_RATE / 2.0, n_freq)
    frac = (freqs / (SAMPLE_RATE / 2.0)).clamp(0.0, 1.0)
    env = sigma_high + (sigma_low - sigma_high) * (1.0 - frac).pow(1.5)
    return env.view(1, 1, n_freq, 1)


class CubicSpectralTransform(nn.Module):
    """Exact-invertible 48 kHz stereo M/S c=1/3 compressed complex STFT.

    Forward: Z_c = Z * (|Z| + eps)^(-2/3)  (|Z_c| = |Z|^(1/3))
    Inverse: Z   = Z_c * |Z_c|^2
    """

    def __init__(
        self,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        win_length: int = WIN_LENGTH,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.eps = eps
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("sigma_env", build_sigma_envelope(N_FREQ))

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, 2, N] -> [B, 4, 1024, T] float32 (M_r, M_i, S_r, S_i)."""
        wav_f = wav.float()
        B, C, N = wav_f.shape
        if C != 2:
            raise ValueError(f"Expected stereo waveform [B, 2, N], got shape {tuple(wav_f.shape)}")

        mid = (wav_f[:, 0] + wav_f[:, 1]) * SQRT2_INV
        side = (wav_f[:, 0] - wav_f[:, 1]) * SQRT2_INV
        ms = torch.stack([mid, side], dim=1).reshape(B * 2, N)

        stft = torch.stft(
            ms,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        stft = stft[:, :N_FREQ, :].view(B, 2, N_FREQ, -1)

        mag = torch.abs(stft)
        z_c = stft * (mag + self.eps).pow(-2.0 / 3.0)
        return torch.stack([z_c[:, 0].real, z_c[:, 0].imag, z_c[:, 1].real, z_c[:, 1].imag], dim=1)

    def decode(self, spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """[B, 4, 1024, T] -> [B, 2, N] float32."""
        spec_f = spec.float().clamp(-12.0, 12.0)
        B, C, F_bins, T = spec_f.shape
        if C != 4 or F_bins != N_FREQ:
            raise ValueError(f"Expected [B, 4, {N_FREQ}, T], got shape {tuple(spec_f.shape)}")

        z_m = torch.complex(spec_f[:, 0], spec_f[:, 1])
        z_s = torch.complex(spec_f[:, 2], spec_f[:, 3])
        z_c = torch.stack([z_m, z_s], dim=1)

        mag_sq = z_c.real.pow(2) + z_c.imag.pow(2)
        stft = z_c * mag_sq

        nyq = torch.zeros(B, 2, 1, T, device=spec_f.device, dtype=stft.dtype)
        stft_full = torch.cat([stft, nyq], dim=2).reshape(B * 2, N_FREQ_FULL, T)

        ms = torch.istft(
            stft_full,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            length=length,
        ).view(B, 2, -1)

        left = (ms[:, 0] + ms[:, 1]) * SQRT2_INV
        right = (ms[:, 0] - ms[:, 1]) * SQRT2_INV
        return torch.stack([left, right], dim=1)
