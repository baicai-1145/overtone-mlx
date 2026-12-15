"""Streaming PCM output for HTTP API worker threads."""

from __future__ import annotations

import io
import math
import struct
from collections.abc import Iterator
from typing import BinaryIO

import av
import numpy as np
import soundfile as sf

from .inference import Overtone, _decode_container
from .spectral import SAMPLE_RATE

__all__ = ["FRAME_BYTES", "WAV_HEADER_BYTES", "InvalidAudio", "iter_pcm", "wav_header"]

FRAME_BYTES = 6  # stereo PCM_24
WAV_HEADER_BYTES = 44

# Only allow single-file demuxers. Disable protocols before probing so a
# playlist or an external reference cannot open another file or a URL.
_OPEN_OPTIONS = {
    "format_whitelist": "wav,flac,mp3,aac,mov,mp4,m4a,3gp,3g2,mj2,ogg,opus",
    "protocol_whitelist": "none",
}

_CORRUPT = "Could not decode audio"
_NO_TRACK = "Audio file contains no audio track"
_TOO_LONG = "Audio exceeds the duration limit"


class InvalidAudio(ValueError):
    """The uploaded input is empty, unsupported, corrupt or too long."""


def wav_header(frames: int | None = None) -> bytes:
    """Use unknown sizes for streaming, otherwise write a fixed-length PCM_24 header."""
    if frames is None:
        data_size = riff_size = 0xFFFFFFFF
    else:
        if frames < 0:
            raise ValueError(f"frames must be non-negative, got {frames!r}")
        data_size = frames * FRAME_BYTES
        riff_size = WAV_HEADER_BYTES - 8 + data_size
        if riff_size > 0xFFFFFFFF:
            raise ValueError(f"frames {frames} do not fit in a WAV header")
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, SAMPLE_RATE, SAMPLE_RATE * FRAME_BYTES, FRAME_BYTES, 24)
    return struct.pack("<4sI", b"RIFF", riff_size) + b"WAVE" + fmt + struct.pack("<4sI", b"data", data_size)


def iter_pcm(model: Overtone, source: BinaryIO, *, max_seconds: float) -> Iterator[tuple[bytes, float | None]]:
    """Yield (enhanced PCM_24 bytes, duration seconds) for one seekable upload.

    The container is opened once with restrictive options. Chunks are interleaved
    stereo 48 kHz PCM_24 without a WAV header, matching enhance_file's defaults.
    Duration comes from metadata (None when unknown). InvalidAudio is raised for
    bad or over-long input. Model errors propagate.
    """
    limit = float(max_seconds)
    if not (math.isfinite(limit) and limit > 0):
        raise ValueError(f"max_seconds must be finite and positive, got {max_seconds!r}")
    try:
        source.seek(0)
        container = av.open(source, mode="r", options=_OPEN_OPTIONS)
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise InvalidAudio(_CORRUPT) from exc
    with container:
        if not container.streams.audio:
            raise InvalidAudio(_NO_TRACK)
        duration = _duration(container)
        if duration is not None and duration > limit:
            raise InvalidAudio(_TOO_LONG)
        decoded = _decode_checked(container, int(limit * SAMPLE_RATE))
        for block in model._enhance_blocks(decoded, 2, "euler", 2.72, 0.25, 42):
            yield _pcm24(block), duration


def _duration(container: av.container.InputContainer) -> float | None:
    if container.duration is not None and container.duration > 0:
        return container.duration / 1_000_000
    stream = container.streams.audio[0]
    if stream.duration is not None and stream.duration > 0 and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    return None


def _decode_checked(container: av.container.InputContainer, max_samples: int) -> Iterator[np.ndarray]:
    total = 0
    try:
        for block in _decode_container(container):
            total += block.shape[1]
            if total > max_samples:
                raise InvalidAudio(_TOO_LONG)
            yield block
    except InvalidAudio:
        raise
    except (RuntimeError, av.error.FFmpegError, OSError, ValueError) as exc:
        raise InvalidAudio(_CORRUPT) from exc


def _pcm24(block: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with sf.SoundFile(buffer, "w", samplerate=SAMPLE_RATE, channels=2, format="RAW", subtype="PCM_24") as writer:
        writer.write(np.clip(block.T, -1.0, 1.0))
    return buffer.getvalue()
