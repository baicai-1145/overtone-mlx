"""Overtone inference adapted for MLX with streaming audio I/O and overlap-add."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from functools import cache
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import mlx.core as mx
import numpy as np
import soundfile as sf

from .kernels import ResidualConv
from .models import BaseConfig, OvertoneFlowModel, SmallConfig
from .spectral import HOP_LENGTH, SAMPLE_RATE

DEFAULT_REPO = "mrfakename/overtone"
_INFERENCE_LOCK = threading.Lock()

VARIANTS = {
    "base": ("overtone-base.safetensors", "overtone-base.json"),
    "small": ("overtone-small.safetensors", "overtone-small.json"),
}


@cache
def _inference_stream(device: mx.Device) -> mx.Stream:
    # mpv warms up and serves chunks on different threads. Access is serialized
    # by _INFERENCE_LOCK so the compiled graph can use the same stream throughout.
    return mx.new_thread_unsafe_stream(device)


def resolve_device(device: str | mx.Device = "auto") -> mx.Device:
    if isinstance(device, mx.Device):
        return device
    if device in ("auto", "mlx", "gpu"):
        return mx.Device(mx.gpu)
    if device == "cpu":
        return mx.Device(mx.cpu)
    raise ValueError(f"Unknown MLX device {device!r}, expected auto, mlx, gpu or cpu")


def _load_weights(path: str | Path, dtype: mx.Dtype) -> list[tuple[str, mx.array]]:
    weights = []
    for name, value in mx.load(str(path)).items():
        # MLX Sequential stores modules under 'layers'. Conv2d uses OHWI kernels.
        for prefix in ("t_embedder.mlp", "adaLN", "film"):
            name = name.replace(f"{prefix}.", f"{prefix}.layers.")
        if value.ndim == 4 and name.endswith(".weight"):
            value = mx.contiguous(value.transpose(0, 2, 3, 1))
        value = value.astype(dtype)
        if name.endswith((".mlp.w12.weight", ".qkv.weight")) and dtype == mx.float16:
            # Store the projections in the layout consumed by the fused kernels.
            value = mx.contiguous(value.T).T
        weights.append((name, value))
    return weights


def _decode_container(container: av.container.InputContainer, max_seconds: float | None = None) -> Iterator[np.ndarray]:
    remaining = int(max_seconds * SAMPLE_RATE) if max_seconds is not None else None
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SAMPLE_RATE, frame_size=32768)
    decoded = False
    for frame in chain(container.decode(audio=0), [None]):  # Flush delayed samples at EOF.
        for output in resampler.resample(frame):
            decoded = True
            samples = output.to_ndarray()[:, :remaining]
            yield np.clip(samples, -1.0, 1.0)
            if remaining is not None:
                remaining -= samples.shape[1]
                if remaining <= 0:
                    return
    if not decoded:
        raise RuntimeError(f"Could not decode audio from {container.name}")


def _decode(path: str | Path, max_seconds: float | None = None) -> Iterator[np.ndarray]:
    with av.open(str(path)) as container:
        yield from _decode_container(container, max_seconds)


def load_audio(path: str | Path, max_seconds: float | None = None) -> np.ndarray:
    """Decode audio to float32 [2, N] at 48 kHz."""
    return np.concatenate(list(_decode(path, max_seconds)), axis=1)


def _windows(blocks: Iterable[np.ndarray], size: int, hop: int) -> Iterator[tuple[np.ndarray, bool]]:
    """Reuse a single stereo buffer, yielding a view and an end-of-input flag."""
    buf = np.empty((2, size), dtype=np.float32)
    filled = 0
    for block in blocks:
        while block.shape[1]:
            if filled == size:
                yield buf, False
                filled -= hop
                buf[:, :filled] = buf[:, hop:]
            count = min(size - filled, block.shape[1])
            buf[:, filled : filled + count] = block[:, :count]
            filled += count
            block = block[:, count:]
    if filled:
        yield buf[:, :filled], True


def save_audio(path: str | Path, wav: np.ndarray, subtype: str = "PCM_24") -> None:
    """Write [2, N] float32 audio at 48 kHz to FLAC or WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(wav.T, -1.0, 1.0), SAMPLE_RATE, subtype=subtype)


class Overtone:
    """Stereo 48 kHz bandwidth extension and codec restoration model."""

    def __init__(
        self,
        model: OvertoneFlowModel,
        device: mx.Device,
        dtype: mx.Dtype,
    ) -> None:
        self.model = model
        self.device = device
        self.dtype = dtype

    @classmethod
    def from_local(
        cls,
        weights_path: str | Path,
        config_path: str | Path,
        device: str | mx.Device = "auto",
        fp16: bool = True,
    ) -> "Overtone":
        dev = resolve_device(device)
        dtype = mx.float16 if fp16 else mx.float32
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        arch = cfg_dict.get("arch", "base")
        if arch not in VARIANTS:
            raise ValueError(f"Unknown architecture {arch!r}")
        cfg = BaseConfig.from_dict(cfg_dict) if arch == "base" else SmallConfig.from_dict(cfg_dict)
        with _INFERENCE_LOCK, mx.stream(_inference_stream(dev)):
            model = OvertoneFlowModel(cfg)
            model.net.load_weights(_load_weights(weights_path, dtype))
            tiles = [layer.prepare() for _, layer in model.net.named_modules() if isinstance(layer, ResidualConv)]
            mx.eval(model.net.parameters(), tiles)
        return cls(model, dev, dtype)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO,
        variant: str = "base",
        device: str | mx.Device = "auto",
        fp16: bool = True,
        token: str | None = None,
    ) -> "Overtone":
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}, choose from {list(VARIANTS)}")
        weights_file, config_file = VARIANTS[variant]
        if Path(repo_id).is_dir():
            return cls.from_local(Path(repo_id) / weights_file, Path(repo_id) / config_file, device, fp16)

        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(repo_id=repo_id, filename=weights_file, token=token)
        config_path = hf_hub_download(repo_id=repo_id, filename=config_file, token=token)
        return cls.from_local(weights_path, config_path, device=device, fp16=fp16)

    def _enqueue_chunk(self, wav: np.ndarray, steps: int, solver: str, seed: int) -> mx.array:
        # MLX limits are process-wide. Bound queued work and spare buffers only
        # while evaluating this chunk, then restore the caller's settings.
        with _INFERENCE_LOCK, mx.stream(_inference_stream(self.device)):
            # Keep enough work queued to avoid GPU stalls on the M4. Smaller
            # windows reach similar throughput with half the buffers.
            budget, cache_mib = (256, 192) if wav.shape[-1] < 64 * HOP_LENGTH else (512, 384)
            old_limit = mx.set_memory_limit(min(mx.get_memory_limit(), budget << 20))
            old_cache = mx.set_cache_limit(cache_mib << 20)
            try:
                if old_cache < cache_mib << 20:
                    mx.set_cache_limit(old_cache)
                x = mx.array(np.ascontiguousarray(wav, dtype=np.float32))[None]
                y = self.model.enhance_wav(x, steps=steps, solver=solver, seed=seed)[0]
                mx.async_eval(y)
                return y
            finally:
                mx.set_cache_limit(old_cache)
                mx.set_memory_limit(old_limit)

    @staticmethod
    def _finish_chunk(chunk: mx.array) -> np.ndarray:
        with _INFERENCE_LOCK:
            return np.asarray(chunk)

    def _enhance_chunk(self, wav: np.ndarray, steps: int, solver: str, seed: int) -> np.ndarray:
        return self._finish_chunk(self._enqueue_chunk(wav, steps, solver, seed))

    def _enhance_blocks(
        self,
        blocks: Iterable[np.ndarray],
        steps: int,
        solver: str,
        chunk_seconds: float,
        overlap: float,
        seed: int,
    ) -> Iterator[np.ndarray]:
        if not 0 <= overlap < 1 or chunk_seconds <= 0:
            raise ValueError("Expected 0 <= overlap < 1 and positive chunk_seconds")
        # A centered STFT adds a frame, so 255 hops give the trained 256 frames.
        size = max(63, round(chunk_seconds * SAMPLE_RATE / HOP_LENGTH)) * HOP_LENGTH
        hop = max(HOP_LENGTH * 8, int(size * (1.0 - overlap)))
        fade = size - hop
        ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
        if fade == 1:
            ramp[0] = 0.5
        signal = np.zeros((2, size), dtype=np.float32)
        weight = np.zeros(size, dtype=np.float32)

        def predictions():
            # Queue one window ahead so decoding, overlap-add and file writes
            # can run while the GPU works. No lock is held across a yield.
            previous = None
            for i, (seg, final) in enumerate(_windows(blocks, size, hop)):
                length = seg.shape[1]
                if i and length < size:
                    seg = np.pad(seg, ((0, 0), (0, size - length)), mode="reflect")
                current = self._enqueue_chunk(seg, steps, solver, seed + i)
                if previous is not None:
                    yield self._finish_chunk(previous), size, False
                if final:
                    yield self._finish_chunk(current), length, True
                previous = current

        for i, (chunk, length, final) in enumerate(predictions()):
            if i == 0 and final:
                yield chunk
                return
            win = np.ones(size, dtype=np.float32)
            if i:
                win[:fade] = ramp
            if fade and not final:
                win[-fade:] *= ramp[::-1]
            signal += chunk * win
            weight += win
            emit = length if final else hop
            yield signal[:, :emit] / weight[:emit]
            if not final:
                signal[:, :fade] = signal[:, hop:]
                weight[:fade] = weight[hop:]
                signal[:, fade:] = 0
                weight[fade:] = 0

    def enhance(
        self,
        wav: np.ndarray,
        steps: int = 2,
        solver: str = "euler",
        chunk_seconds: float = 2.72,
        overlap: float = 0.25,
        seed: int = 42,
    ) -> np.ndarray:
        """Enhance mono or stereo 48 kHz audio, returning float32 [2, N]."""
        if wav.ndim == 1:
            wav = np.broadcast_to(wav, (2, wav.size))
        if wav.ndim != 2 or wav.shape[0] != 2 or not wav.shape[1]:
            raise ValueError(f"Expected nonempty [2, N] stereo array, got {wav.shape}")

        out = np.empty(wav.shape, dtype=np.float32)
        pos = 0
        for block in self._enhance_blocks([wav], steps, solver, chunk_seconds, overlap, seed):
            out[:, pos : pos + block.shape[1]] = block
            pos += block.shape[1]
        return out

    def enhance_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        steps: int = 2,
        solver: str = "euler",
        seed: int = 42,
        subtype: str = "PCM_24",
        *,
        chunk_seconds: float = 2.72,
        overlap: float = 0.25,
        return_audio: bool = True,
    ) -> np.ndarray | int:
        """Stream to disk. Set return_audio=False to retain only the sample count."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        blocks = self._enhance_blocks(_decode(input_path), steps, solver, chunk_seconds, overlap, seed)
        saved = []
        count = 0
        # Publish only complete files, including when restoring a file in place.
        with NamedTemporaryFile(dir=dest.parent, suffix=dest.suffix, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with sf.SoundFile(path, "w", samplerate=SAMPLE_RATE, channels=2, subtype=subtype) as writer:
                for block in blocks:
                    writer.write(np.clip(block.T, -1.0, 1.0))
                    count += block.shape[1]
                    if return_audio:
                        saved.append(block)
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)
        return np.concatenate(saved, axis=1) if return_audio else count
