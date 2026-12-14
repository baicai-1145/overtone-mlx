"""Run with python -m unittest discover -s tests. Local checkpoints are optional."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import soundfile as sf

from overtone import Overtone, SAMPLE_RATE, load_audio
from overtone.blocks import FiLMResBlock2D
from overtone.cli import main
from overtone.inference import resolve_device
from overtone.kernels import IOConv, ResidualConv, group_silu, project, project_qkv, project_swiglu
from overtone.models import _up
from overtone.spectral import CubicSpectralTransform, HOP_LENGTH, N_FFT

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"


class SpectralTests(unittest.TestCase):
    def test_analysis_and_overlap_add(self):
        rng = np.random.default_rng(42)
        wav = rng.normal(0, 0.1, (2, 2, 4099)).astype(np.float32)
        transform = CubicSpectralTransform()
        spec = transform.encode(mx.array(wav))

        ms = np.stack([wav[:, 0] + wav[:, 1], wav[:, 0] - wav[:, 1]], axis=1) / np.sqrt(2)
        padded = np.pad(ms, ((0, 0), (0, 0), (1024, 1024)), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT, axis=-1)[:, :, ::HOP_LENGTH]
        window = np.hanning(N_FFT + 1)[:-1]
        z = np.fft.rfft(frames * window)
        z[..., -1] = 0
        compressed = z[..., :-1] * (np.abs(z[..., :-1]) + 1e-7) ** (-2 / 3)
        expected = np.stack([compressed.real, compressed.imag], axis=2).reshape(2, 4, -1, 1024)
        # Cube-root compression magnifies rounding at near-zero FFT bins.
        diff = np.abs(np.asarray(spec) - expected.swapaxes(2, 3))
        self.assertLess(float(diff.mean()), 2e-6)
        self.assertLess(float(diff.max()), 1e-3)

        signal = np.zeros_like(padded)
        weight = np.zeros(padded.shape[-1])
        for i, frame in enumerate(np.fft.irfft(z).transpose(2, 0, 1, 3)):
            start = i * HOP_LENGTH
            signal[..., start : start + N_FFT] += frame * window
            weight[start : start + N_FFT] += window**2
        ms = signal[..., 1024:-1024] / weight[1024:-1024]
        expected = np.stack([ms[:, 0] + ms[:, 1], ms[:, 0] - ms[:, 1]], axis=1) / np.sqrt(2)
        restored = transform.decode(spec, wav.shape[-1])
        np.testing.assert_allclose(np.asarray(restored), expected, atol=2e-6)

    def test_short_inputs(self):
        transform = CubicSpectralTransform()
        for length in (1, 11, 512, 1024):
            wav = mx.zeros((1, 2, length))
            out = transform.decode(transform.encode(wav), length)
            np.testing.assert_array_equal(np.asarray(out), np.asarray(wav))

    def test_upsampling_matches_nearest_then_conv(self):
        layer = nn.Conv2d(8, 16, 3, padding=1)
        x = mx.random.normal((2, 5, 6, 8))
        for factor in (2, 4, 8):
            ref = layer(mx.repeat(x, factor, axis=1))
            np.testing.assert_allclose(np.asarray(_up(layer, x, factor)), np.asarray(ref), atol=1e-5)


@unittest.skipUnless(mx.metal.is_available(), "requires MLX Metal")
class KernelTests(unittest.TestCase):
    def test_input_output_conv_padding_batch_and_partial_tiles(self):
        for channels, outputs in ((8, 48), (8, 64), (48, 4), (64, 4)):
            layer = IOConv(channels, outputs)
            layer.set_dtype(mx.float16)
            layer.bias = mx.random.normal((outputs,), dtype=mx.float16, key=mx.random.key(42))
            for frames in (64, 65):
                x = mx.random.normal((2, channels, 7, frames), dtype=mx.float16, key=mx.random.key(14))
                x = x.transpose(0, 2, 3, 1)
                expected = mx.conv2d(x, layer.weight, padding=1) + layer.bias
                np.testing.assert_array_equal(np.asarray(layer(x)), np.asarray(expected))

    def test_upsampling_with_skip(self):
        for channels in (48, 64, 96):
            layer = nn.Conv2d(2 * channels, channels, 3, padding=1)
            layer.set_dtype(mx.float16)
            x = mx.random.normal((2, 5, 17, 2 * channels), dtype=mx.float16, key=mx.random.key(10))
            skip = mx.random.normal((2, 20, 17, channels), dtype=mx.float16, key=mx.random.key(11))
            expected = mx.concatenate([_up(layer, x, 4), skip], axis=-1)
            np.testing.assert_array_equal(np.asarray(_up(layer, x, 4, skip)), np.asarray(expected))

    def test_skip_projection_rounding(self):
        w = mx.random.normal((48, 96), dtype=mx.float16, key=mx.random.key(42))
        bias = mx.random.normal((48,), dtype=mx.float16, key=mx.random.key(17))
        for rows in (128, 131):
            x = mx.random.normal((1, 2, rows, 96), dtype=mx.float16, key=mx.random.key(32))
            ref = x @ w.T + bias
            np.testing.assert_array_equal(np.asarray(project(x, w, bias)), np.asarray(ref))

    def test_swiglu_keeps_both_half_precision_rounding_steps(self):
        for dim, hidden in ((320, 896), (384, 1024)):
            w = mx.random.normal((hidden * 2, dim), dtype=mx.float16, key=mx.random.key(42))
            for rows in (128, 129):
                x = mx.random.normal((1, rows, dim), dtype=mx.float16, key=mx.random.key(3)) * 0.1
                a, b = mx.split(x @ w.T, 2, axis=-1)
                expected = nn.silu(a) * b
                np.testing.assert_array_equal(np.asarray(project_swiglu(x, w)), np.asarray(expected))

    def test_short_window_skip_matches_native_convolution(self):
        block = FiLMResBlock2D(384, 192, 256)
        block.set_dtype(mx.float16)
        block.conv2.weight = mx.zeros_like(block.conv2.weight)
        block.conv2.bias = mx.zeros_like(block.conv2.bias)
        x = mx.random.normal((1, 64, 5, 384), dtype=mx.float16, key=mx.random.key(42))
        y = block(x, mx.zeros((1, 256), dtype=mx.float16))
        np.testing.assert_array_equal(np.asarray(y), np.asarray(block.skip(x)))

    def test_group_norm_partial_tile_and_film(self):
        x = mx.random.normal((2, 33, 17, 48), dtype=mx.float16, key=mx.random.key(42))
        norm = nn.GroupNorm(8, 48, pytorch_compatible=True)
        norm.set_dtype(mx.float16)
        film = (x[:, :1, :1] * 0.1, x[:, :1, 1:2] * 0.2)
        for cond in (None, film):
            ref = norm(x)
            if cond is not None:
                ref = ref * (1 + cond[1]) + cond[0]
            got = group_silu(x, norm, cond)
            np.testing.assert_allclose(np.asarray(got), np.asarray(nn.silu(ref)), atol=0.005, rtol=0.002)

    def test_attention_layout_and_rotation(self):
        q, k = nn.RMSNorm(64, eps=1e-6), nn.RMSNorm(64, eps=1e-6)
        q.weight = mx.linspace(0.5, 1.5, 64).astype(mx.float16)
        k.weight = mx.contiguous(q.weight[::-1])
        for heads, length in ((5, 32), (6, 33), (5, 3)):
            dim = heads * 64
            w = mx.random.normal((3 * dim, dim), dtype=mx.float16, key=mx.random.key(12))
            x = mx.random.normal((length, 2, dim), dtype=mx.float16, key=mx.random.key(3)).swapaxes(0, 1)
            qkv = (x @ w.T).reshape(2, length, 3, heads, 64)
            for rope in (False, True):
                got = project_qkv(x, w, q, k, rope)
                np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(qkv[:, :, 2].swapaxes(1, 2)))
                for i, layer in enumerate((q, k)):
                    ref = layer(qkv[:, :, i]).swapaxes(1, 2)
                    if rope:
                        ref = mx.fast.rope(ref, 64, traditional=False, base=10000, scale=1, offset=0)
                    np.testing.assert_allclose(np.asarray(got[i]), np.asarray(ref), atol=0.005, rtol=0.002)

    def test_winograd_and_partial_windows(self):
        for channels, outputs in ((48, 48), (96, 48), (64, 64), (96, 96)):
            conv = ResidualConv(channels, outputs)
            norm = nn.GroupNorm(8, channels, pytorch_compatible=True)
            conv.set_dtype(mx.float16)
            norm.set_dtype(mx.float16)
            conv.prepare()
            for width in (16, 32, 12, 13):
                x = mx.random.normal((1, 8, width, channels), dtype=mx.float16, key=mx.random.key(21))
                film = (x[:, :1, :1] * 0.1, x[:, :1, 1:2] * 0.2) if channels == outputs else None
                skip = x if film else None
                ref = mx.conv2d(group_silu(x, norm, film), conv.weight, padding=1) + conv.bias
                ref = np.asarray(ref + skip if film else ref).astype(np.float32)
                out = np.asarray(conv.activated(x, norm, film, skip))
                if width in (16, 32):
                    self.assertLess(np.linalg.norm(out - ref) / np.linalg.norm(ref), 0.01)
                else:
                    np.testing.assert_array_equal(out, ref)


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.model = Overtone(None, resolve_device(), mx.float16)
        stub = patch.object(self.model, "_enqueue_chunk", side_effect=lambda seg, *_: seg.copy())
        stub.start()
        self.addCleanup(stub.stop)

    def test_overlap_add_and_tail(self):
        wav = np.random.default_rng(9).normal(size=(2, 96001)).astype(np.float32)
        for overlap in (0.0, 0.25, 0.625):
            result = self.model.enhance(wav, chunk_seconds=0.672, overlap=overlap)
            np.testing.assert_allclose(result, wav, atol=1e-6)
        mono = self.model.enhance(wav[0, :123])
        np.testing.assert_array_equal(mono[0], mono[1])

    def test_queued_windows_keep_audio_order_and_seed(self):
        seeds = []

        class Probe:
            def enhance_wav(self, x, steps, solver, seed):
                seeds.append(seed)
                return x + seed

        model = Overtone(Probe(), resolve_device(), mx.float16)
        size = 63 * HOP_LENGTH
        wav = np.random.default_rng(42).normal(size=(2, 3 * size + 97)).astype(np.float32)
        blocks = model._enhance_blocks([wav], 2, "euler", 0.672, 0, 7)
        for i, block in enumerate(blocks):
            self.assertEqual(len(seeds), min(i + 2, 4))
            np.testing.assert_array_equal(block, wav[:, i * size : (i + 1) * size] + (7 + i))
        self.assertEqual(seeds, [7, 8, 9, 10])

    def test_inference_budget_and_restore_on_failure(self):
        class Probe:
            def enhance_wav(self, *args, **kwargs):
                self.limit = mx.get_memory_limit()
                self.cache = mx.set_cache_limit(0)
                raise RuntimeError("interrupted")

        probe = Probe()
        model = Overtone(probe, resolve_device(), mx.float16)
        for hops, limit, cache, budget, spare in (
            (255, 1024, 1024, 512, 384),
            (64, 1024, 1024, 512, 384),
            (63, 1024, 1024, 256, 192),
            (255, 128, 32, 128, 32),
        ):
            wav = np.zeros((2, hops * HOP_LENGTH), np.float32)
            previous = mx.set_memory_limit(limit << 20)
            previous_cache = mx.set_cache_limit(cache << 20)
            try:
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    model._enhance_chunk(wav, 2, "euler", 42)
                self.assertEqual(mx.get_memory_limit(), limit << 20)
                self.assertEqual(mx.set_cache_limit(cache << 20), cache << 20)
                self.assertEqual(probe.limit, budget << 20)
                self.assertEqual(probe.cache, spare << 20)
            finally:
                mx.set_cache_limit(previous_cache)
                mx.set_memory_limit(previous)

    def test_fast_cli_and_explicit_overrides(self):
        with patch.object(Overtone, "from_pretrained") as load, patch("builtins.print"):
            load.return_value.device = resolve_device()
            write = load.return_value.enhance_file
            write.return_value = SAMPLE_RATE
            main(["in.wav", "out.flac", "--fast", "--repo", "weights"])
            self.assertEqual(load.call_args.kwargs["variant"], "small")
            self.assertEqual(write.call_args.kwargs["steps"], 2)
            self.assertEqual(write.call_args.kwargs["chunk_seconds"], 2.72)
            self.assertEqual(write.call_args.kwargs["overlap"], 0.25)
            self.assertFalse(write.call_args.kwargs["return_audio"])
            main(["in.wav", "out.flac", "--fast", "--steps", "3", "--overlap", "0"])
            self.assertEqual(write.call_args.kwargs["steps"], 3)
            self.assertEqual(write.call_args.kwargs["overlap"], 0)

    def test_streaming_flac_and_failed_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.wav"
            dest = Path(tmp) / "out.flac"
            sf.write(src, np.linspace(-0.75, 0.75, 130561), SAMPLE_RATE)
            wav = load_audio(src)
            count = self.model.enhance_file(src, dest, return_audio=False)
            self.assertEqual(count, wav.shape[1])
            np.testing.assert_allclose(load_audio(dest), wav, atol=3e-7)
            previous = dest.read_bytes()
            self.model._enqueue_chunk.side_effect = RuntimeError("interrupted")
            with self.assertRaises(RuntimeError):
                self.model.enhance_file(src, dest, return_audio=False)
            self.assertEqual(dest.read_bytes(), previous)


@unittest.skipUnless((WEIGHTS / "overtone-small.safetensors").exists(), "no local checkpoint")
class CheckpointTests(unittest.TestCase):
    def test_two_step_fidelity_against_standard_mlx(self):
        wav = load_audio(ROOT / "samples/dreams_input.mp3")[:, : 63 * HOP_LENGTH]
        with patch("overtone.kernels._metal", return_value=False):
            reference = Overtone.from_pretrained(str(WEIGHTS), variant="small").enhance(wav)
        actual = Overtone.from_pretrained(str(WEIGHTS), variant="small").enhance(wav)
        self.assertLess(np.linalg.norm(actual - reference) / np.linalg.norm(reference), 1e-3)

        def treble_power(x):
            spectrum = np.fft.rfft(x * np.hanning(x.shape[1]))
            freq = np.fft.rfftfreq(x.shape[1], 1 / SAMPLE_RATE)
            return np.mean(np.abs(spectrum[:, (freq >= 12000) & (freq < 20000)]) ** 2)

        difference_db = 10 * np.log10(treble_power(actual) / treble_power(reference))
        self.assertLess(abs(difference_db), 0.1)

    def test_inference_on_request_thread(self):
        wav = load_audio(ROOT / "samples/dreams_input.mp3", max_seconds=0.125)
        initial_limit = mx.get_memory_limit()
        with ThreadPoolExecutor(max_workers=1) as pool:
            for variant in ("small", "base"):
                if not (WEIGHTS / f"overtone-{variant}.safetensors").exists():
                    continue
                model = Overtone.from_pretrained(str(WEIGHTS), variant=variant)
                self.assertEqual(model.dtype, mx.float16)
                self.assertEqual(model.device.type, mx.gpu)
                first = model.enhance(wav)
                second = pool.submit(model.enhance, wav).result()
                np.testing.assert_array_equal(first, second)
                self.assertEqual(first.shape, wav.shape)
                self.assertEqual(first.dtype, np.float32)
                self.assertTrue(np.isfinite(first).all())
                self.assertGreater(np.std(first - wav), 1e-5)
                mid = model.enhance(wav, solver="midpoint", seed=7)
                self.assertTrue(np.isfinite(mid).all())
                self.assertFalse(np.array_equal(first, mid))
        self.assertEqual(mx.get_memory_limit(), initial_limit)
