"""Tests for the streaming PCM iterator consumed by API worker threads."""

from __future__ import annotations

import io
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
import soundfile as sf

from overtone import api_audio
from overtone.api_audio import (
    FRAME_BYTES,
    WAV_HEADER_BYTES,
    InvalidAudio,
    iter_pcm,
    wav_header,
)
from overtone.inference import Overtone

RATE = 48000
ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".tmp"
TMP.mkdir(exist_ok=True)


class FakeModel:
    """Deterministic Overtone stand-in that records its call arguments."""

    def __init__(self, piece: int = 16384, fail_after: int | None = None):
        self.calls: list[tuple] = []
        self.pulled = self.emitted = 0
        self._piece, self._fail_after = piece, fail_after

    def _enhance_blocks(self, blocks, steps, solver, chunk_seconds, overlap, seed):
        self.calls.append((steps, solver, chunk_seconds, overlap, seed))
        buf = np.zeros((2, 0), dtype=np.float32)
        for block in blocks:
            self.pulled += 1
            if self._fail_after is not None and self.pulled > self._fail_after:
                raise RuntimeError("model inference failed")
            buf = np.concatenate([buf, block], axis=1)
            while buf.shape[1] >= self._piece:
                self.emitted += self._piece
                yield np.clip(buf[:, : self._piece] * 0.75 + 0.05, -1.0, 1.0)
                buf = buf[:, self._piece :]
        if buf.shape[1]:
            self.emitted += buf.shape[1]
            yield np.clip(buf * 0.75 + 0.05, -1.0, 1.0)


def binary(data: bytes) -> io.BytesIO:
    return io.BytesIO(data)


def soundfile_bytes(samples: np.ndarray, fmt: str, subtype: str) -> bytes:
    buffer = io.BytesIO()
    with sf.SoundFile(buffer, "w", samplerate=RATE, channels=2, format=fmt, subtype=subtype) as writer:
        writer.write(samples)
    return buffer.getvalue()


def make_wav(seconds: float, seed: int = 0) -> bytes:
    samples = np.random.default_rng(seed).normal(0, 0.7, (round(seconds * RATE), 2)).astype(np.float32)
    samples[0, 0], samples[1, 0] = 1.5, -1.5
    return soundfile_bytes(np.clip(samples, -1.0, 1.0), "WAV", "PCM_24")


def encode(fmt: str, codec: str) -> bytes:
    out = io.BytesIO()
    with av.open(out, "w", format=fmt) as container:
        stream = container.add_stream(codec, rate=RATE)
        stream.layout, stream.format = "stereo", "fltp"
        size = stream.codec_context.frame_size or 1024
        for start in range(0, RATE // 2, size):
            samples = np.zeros((size, 2), dtype=np.float32).T.copy()
            frame = av.AudioFrame.from_ndarray(samples, format=stream.format, layout=stream.layout)
            frame.sample_rate, frame.pts = RATE, start
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return out.getvalue()


def video_only_mp4() -> bytes:
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype=np.uint8), format="rgb24")
        frame.pts = 0
        for packet in (*stream.encode(frame), *stream.encode(None)):
            container.mux(packet)
    return out.getvalue()


class WavHeaderTests(unittest.TestCase):
    def test_header_fields(self):
        header = wav_header()
        self.assertEqual(len(header), WAV_HEADER_BYTES)
        fields = struct.unpack("<4sI4s4sIHHIIHH4sI", header)
        self.assertEqual(fields, (b"RIFF", 0xFFFFFFFF, b"WAVE", b"fmt ", 16, 1, 2, RATE, 288000, FRAME_BYTES, 24, b"data", 0xFFFFFFFF))
        wav = make_wav(0.25)
        self.assertEqual(wav_header((len(wav) - WAV_HEADER_BYTES) // FRAME_BYTES), wav[:WAV_HEADER_BYTES])
        self.assertEqual(struct.unpack("<4sI4s4sIHHIIHH4sI", wav_header(0))[1], 36)
        for bad in (-1, 1 << 40):
            with self.assertRaises(ValueError):
                wav_header(bad)


class IterPcmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def frames(self, chunks) -> int:
        return sum(len(chunk) for chunk, _ in chunks) // FRAME_BYTES

    def test_matches_enhance_file_and_defaults(self):
        data = make_wav(1.2, seed=3)
        src = self.tmp / "upload"
        src.write_bytes(data)
        model = FakeModel()
        chunks = list(iter_pcm(model, binary(data), max_seconds=10.0))
        self.assertEqual(model.calls, [(2, "euler", 2.72, 0.25, 42)])
        self.assertEqual(len(chunks), 4)
        self.assertEqual(self.frames(chunks), round(1.2 * RATE))
        self.assertTrue(all(chunk and len(chunk) % FRAME_BYTES == 0 and not chunk.startswith(b"RIFF") for chunk, _ in chunks))
        self.assertTrue(all(d is not None and abs(d - 1.2) < 1e-6 for _, d in chunks))
        pcm = b"".join(chunk for chunk, _ in chunks)
        Overtone.enhance_file(FakeModel(), src, self.tmp / "out.wav")
        reference = (self.tmp / "out.wav").read_bytes()
        self.assertEqual(pcm, reference[WAV_HEADER_BYTES:])
        self.assertEqual(wav_header(self.frames(chunks)) + pcm, reference)

    def test_streams_lazily_and_keeps_spooled_source_open(self):
        with tempfile.SpooledTemporaryFile(max_size=1) as handle:
            handle.write(make_wav(3.0, seed=2))
            handle.seek(0, io.SEEK_END)  # upload position is not trusted
            model = FakeModel(piece=24000)
            iterator = iter_pcm(model, handle, max_seconds=10.0)
            chunk, duration = next(iterator)
            self.assertEqual(len(chunk), 24000 * FRAME_BYTES)
            self.assertAlmostEqual(duration, 3.0, places=6)
            self.assertEqual(model.emitted, 24000)  # only the first window was enhanced
            self.assertLess(model.pulled, 10)
            iterator.close()
            self.assertFalse(handle.closed)

    def test_bad_inputs_raise_invalid_audio(self):
        wav = make_wav(0.2)
        cases = {
            "empty": b"",
            "garbage": b"this is not audio\n" * 32,
            "truncated": wav[:20],
            "header-only": wav[:44],
            "video-only": video_only_mp4(),
            "hls-playlist": f"#EXTM3U\n#EXT-X-TARGETDURATION:8\n#EXTINF:8,\n{self.tmp}/x.mp3\n#EXT-X-ENDLIST\n".encode(),
            "concat": f"ffconcat version 1.0\nfile '{self.tmp}/x.mp3'\n".encode(),
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                model = FakeModel()
                with self.assertRaises(InvalidAudio) as ctx:
                    list(iter_pcm(model, binary(data), max_seconds=10.0))
                self.assertIsInstance(ctx.exception, ValueError)
                self.assertEqual(model.emitted, 0)
                self.assertNotIn(str(self.tmp), str(ctx.exception))

    def test_duration_limits(self):
        data = make_wav(3.0, seed=7)
        model = FakeModel()
        with self.assertRaises(InvalidAudio):
            list(iter_pcm(model, binary(data), max_seconds=1.0))
        self.assertEqual(model.calls, [])  # metadata rejected before decoding
        self.assertEqual(self.frames(list(iter_pcm(FakeModel(), binary(data), max_seconds=3.0))), 3 * RATE)
        with mock.patch.object(api_audio, "_duration", return_value=None):
            model = FakeModel()
            with self.assertRaises(InvalidAudio):
                list(iter_pcm(model, binary(data), max_seconds=1.0))
            self.assertLess(model.emitted, RATE)  # decoded guard stops early
        for bad in (0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                list(iter_pcm(FakeModel(), binary(data), max_seconds=bad))

    def test_model_failures_propagate(self):
        model = FakeModel(fail_after=1)
        with self.assertRaises(RuntimeError) as ctx:
            list(iter_pcm(model, binary(make_wav(1.5)), max_seconds=10.0))
        self.assertNotIsInstance(ctx.exception, InvalidAudio)
        self.assertEqual(str(ctx.exception), "model inference failed")

    def test_opens_once_with_restrictive_options(self):
        target = self.tmp / "audio.mp3"
        target.write_bytes(encode("mp3", "mp3"))
        playlist = self.tmp / "list.m3u8"
        playlist.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:8\n#EXTINF:8.0,\n{target}\n#EXT-X-ENDLIST\n")
        with av.open(str(playlist), mode="r") as container:  # unrestricted PyAV follows it
            self.assertEqual(container.format.name, "hls")
        real_open = av.open
        seen = []
        with mock.patch("av.open", side_effect=lambda *a, **k: seen.append(k.get("options")) or real_open(*a, **k)):
            list(iter_pcm(FakeModel(), binary(make_wav(0.3)), max_seconds=10.0))
            with self.assertRaises(InvalidAudio):
                list(iter_pcm(FakeModel(), binary(playlist.read_bytes()), max_seconds=10.0))
        self.assertEqual(len(seen), 2)
        for options in seen:
            self.assertEqual(options["protocol_whitelist"], "none")
            self.assertFalse({"hls", "concat"} & set(options["format_whitelist"].split(",")))

    def test_common_formats(self):
        silent = np.zeros((RATE // 2, 2), dtype=np.float32)
        sources = {
            "flac": binary(soundfile_bytes(silent, "FLAC", "PCM_16")),
            "ogg-vorbis": binary(soundfile_bytes(silent, "OGG", "VORBIS")),
            "ogg-opus": binary(soundfile_bytes(silent, "OGG", "OPUS")),
            "aac": binary(encode("adts", "aac")),
            "mp3": binary(encode("mp3", "mp3")),
            "m4a": binary(encode("mp4", "aac")),
        }
        for name, source in sources.items():
            with self.subTest(format=name):
                chunks = list(iter_pcm(FakeModel(), source, max_seconds=8.5))
                self.assertGreater(self.frames(chunks), 0)
                self.assertAlmostEqual(chunks[0][1], self.frames(chunks) / RATE, delta=0.4)


if __name__ == "__main__":
    unittest.main()
