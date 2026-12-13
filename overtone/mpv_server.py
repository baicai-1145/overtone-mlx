"""HTTP Range-seekable streaming 48 kHz WAV server for mpv and compatible players.

Exposes any audio/video file (MP3, AAC, Opus, FLAC, MKV, MP4, ...) as a virtual
48 kHz 16-bit stereo WAV with full HTTP Range seeking and overlap-add chunking.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import av
import numpy as np
import torch

from .inference import DEFAULT_REPO, Overtone
from .spectral import HOP_LENGTH, SAMPLE_RATE

# Deterministic overlap-add grid aligned to STFT hop (512 samples)
CHUNK_LEN = 255 * HOP_LENGTH  # 130,560 samples = 2.72s (matches training window)
STEP_LEN = 192 * HOP_LENGTH   # 98,304 samples  = 2.048s emitted per block
FADE_LEN = CHUNK_LEN - STEP_LEN  # 32,256 samples = 0.672s cosine crossfade
RAMP = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, FADE_LEN, dtype=np.float32)))).astype(np.float32)

BYTES_PER_FRAME = 4  # 2 channels * int16 (2 bytes)
WAV_HEADER_SIZE = 44


def default_state_file() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "overtone" / "mpv-server.json"


def build_wav_header(total_samples: int, sr: int = SAMPLE_RATE, channels: int = 2) -> bytes:
    """Build a standard 44-byte RIFF/WAVE header for 16-bit signed stereo PCM."""
    data_size = total_samples * channels * 2
    riff_size = min(0xFFFFFFFF, 36 + data_size)
    subchunk2_size = min(0xFFFFFFFF, data_size)
    byte_rate = sr * channels * 2
    block_align = channels * 2
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sr,
        byte_rate,
        block_align,
        16,  # bits per sample
        b"data",
        subchunk2_size,
    )


class AudioSource:
    """Sample-accurate sequential + seekable 48 kHz stereo decoder over PyAV."""

    def __init__(self, path: str, stream_idx: int = 0) -> None:
        self.path = path
        self.stream_idx = stream_idx
        self.lock = threading.Lock()
        self._container: av.container.InputContainer | None = None
        self._stream = None
        self._resampler: av.AudioResampler | None = None
        self._iter = None
        self._buf = np.zeros((2, 0), dtype=np.float32)
        self._buf_start = 0  # sample index at SAMPLE_RATE corresponding to _buf[:, 0]
        self._eof = False

        self.total_samples = self._probe_total_samples()

    def _probe_total_samples(self) -> int:
        with av.open(self.path) as c:
            if self.stream_idx >= len(c.streams.audio):
                raise ValueError(f"Audio stream index {self.stream_idx} out of range ({len(c.streams.audio)} streams)")
            s = c.streams.audio[self.stream_idx]
            dur_s: float | None = None
            if s.duration is not None and s.time_base is not None:
                dur_s = float(s.duration * s.time_base)
            elif c.duration is not None:
                dur_s = float(c.duration) / float(av.time_base)

            if dur_s is not None and dur_s > 0.0:
                return max(1, int(round(dur_s * SAMPLE_RATE)))

            # Fallback for files without container duration metadata
            res = av.AudioResampler(format="flt", layout="stereo", rate=SAMPLE_RATE)
            total = 0
            for frame in c.decode(audio=self.stream_idx):
                for rf in res.resample(frame):
                    arr = rf.to_ndarray()
                    total += arr.shape[1] // 2 if arr.shape[0] == 1 else arr.shape[1]
            for rf in res.resample(None):
                arr = rf.to_ndarray()
                total += arr.shape[1] // 2 if arr.shape[0] == 1 else arr.shape[1]
            return max(1, total)

    def _close_locked(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
        self._container = None
        self._stream = None
        self._resampler = None
        self._iter = None
        self._buf = np.zeros((2, 0), dtype=np.float32)
        self._buf_start = 0
        self._eof = False

    def _open_at_locked(self, target_sample: int) -> None:
        self._close_locked()
        c = av.open(self.path)
        s = c.streams.audio[self.stream_idx]
        res = av.AudioResampler(format="flt", layout="stereo", rate=SAMPLE_RATE)
        self._container = c
        self._stream = s
        self._resampler = res
        self._eof = False

        seek_sec = max(0.0, (target_sample / SAMPLE_RATE) - 1.5)
        synced_pos = False
        if seek_sec > 0.5:
            try:
                if s.time_base is not None:
                    pts = int(seek_sec / float(s.time_base))
                    c.seek(pts, stream=s, backward=True)
                else:
                    c.seek(int(seek_sec * av.time_base), backward=True)
            except Exception:
                # If container is unseekable, decode from start
                seek_sec = 0.0

        self._iter = c.decode(audio=self.stream_idx)
        self._buf = np.zeros((2, 0), dtype=np.float32)
        self._buf_start = 0

        if seek_sec > 0.0:
            # Read first frame to anchor exact PTS sample position after seek
            try:
                frame = next(self._iter)
                if frame.pts is not None and s.time_base is not None:
                    frame_sec = float(frame.pts * s.time_base)
                    if s.start_time is not None:
                        frame_sec -= float(s.start_time * s.time_base)
                    self._buf_start = max(0, int(round(frame_sec * SAMPLE_RATE)))
                    synced_pos = True
                arr = self._resample_frame_locked(frame)
                if arr is not None:
                    self._buf = arr
            except StopIteration:
                self._eof = True
        if not synced_pos and seek_sec == 0.0:
            self._buf_start = 0

    def _resample_frame_locked(self, frame) -> np.ndarray | None:
        chunks = []
        for rf in self._resampler.resample(frame):
            arr = rf.to_ndarray()
            if arr.shape[0] == 1:
                arr = arr.reshape(-1, 2).T
            chunks.append(arr.astype(np.float32))
        if not chunks:
            return None
        return np.concatenate(chunks, axis=-1)

    def read_window(self, start_sample: int, length: int) -> np.ndarray:
        """Read exact [start_sample, start_sample + length) stereo float32 samples at 48 kHz."""
        end_sample = start_sample + length
        with self.lock:
            buf_end = self._buf_start + self._buf.shape[1]
            need_reopen = (
                self._container is None
                or start_sample < self._buf_start
                or start_sample > buf_end + SAMPLE_RATE * 6
            )
            if need_reopen:
                self._open_at_locked(start_sample)

            # Advance decoder until we cover end_sample or hit EOF
            while not self._eof and (self._buf_start + self._buf.shape[1]) < end_sample:
                try:
                    frame = next(self._iter)
                except StopIteration:
                    # Flush resampler tail
                    tail = self._resample_frame_locked(None)
                    if tail is not None and tail.shape[1] > 0:
                        self._buf = np.concatenate([self._buf, tail], axis=-1)
                    self._eof = True
                    break

                arr = self._resample_frame_locked(frame)
                if arr is not None and arr.shape[1] > 0:
                    self._buf = np.concatenate([self._buf, arr], axis=-1)

                # Trim far-behind samples while advancing toward a distant start_sample
                if self._buf_start + self._buf.shape[1] < start_sample - SAMPLE_RATE:
                    drop = self._buf.shape[1]
                    self._buf_start += drop
                    self._buf = np.zeros((2, 0), dtype=np.float32)

            # Extract requested window, reflect/zero padding if past EOF
            out = np.zeros((2, length), dtype=np.float32)
            avail_lo = max(start_sample, self._buf_start)
            avail_hi = min(end_sample, self._buf_start + self._buf.shape[1])
            if avail_hi > avail_lo:
                src_lo = avail_lo - self._buf_start
                src_hi = avail_hi - self._buf_start
                dst_lo = avail_lo - start_sample
                dst_hi = avail_hi - start_sample
                out[:, dst_lo:dst_hi] = self._buf[:, src_lo:src_hi]

            # Keep ~3 seconds behind current start_sample for overlap re-reads, trim older buffer
            keep_from = max(self._buf_start, start_sample - SAMPLE_RATE * 3)
            if keep_from > self._buf_start:
                trim = min(self._buf.shape[1], keep_from - self._buf_start)
                self._buf = self._buf[:, trim:]
                self._buf_start += trim

            return np.clip(out, -1.0, 1.0)

    def close(self) -> None:
        with self.lock:
            self._close_locked()


class OvertoneStreamEngine:
    """Thread-safe chunk cache + single-GPU inference engine with lookahead prefetch."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO,
        variant: str = "small",
        device: str = "auto",
        fp16: bool = True,
        steps: int = 2,
        seed: int = 42,
        cache_chunks: int = 64,
    ) -> None:
        self.repo_id = repo_id
        self.variant = variant
        self.device_arg = device
        self.fp16 = fp16
        self.steps = steps
        self.seed = seed
        self.cache_chunks = cache_chunks

        self.infer_lock = threading.Lock()
        self.cache_lock = threading.Lock()
        self.sources_lock = threading.Lock()

        self.chunk_cache: OrderedDict[tuple[str, int, str, int, int], np.ndarray] = OrderedDict()
        self.sources: OrderedDict[tuple[str, int], AudioSource] = OrderedDict()
        self.prefetch_pool = ThreadPoolExecutor(max_workers=1)
        self.last_activity = time.monotonic()

        self.fb = Overtone.from_pretrained(
            repo_id=repo_id,
            variant=variant,
            device=device,
            fp16=fp16,
            token=os.environ.get("HF_TOKEN"),
        )
        # Warm up GPU/MPS kernels once so the first mpv chunk is fast
        dummy = np.zeros((2, CHUNK_LEN), dtype=np.float32)
        self._run_single_chunk(dummy, seed=self.seed)

    def touch(self) -> None:
        self.last_activity = time.monotonic()

    def switch_variant(self, variant: str) -> None:
        if variant == self.variant:
            return
        with self.infer_lock:
            if variant == self.variant:
                return
            self.fb = Overtone.from_pretrained(
                repo_id=self.repo_id,
                variant=variant,
                device=self.device_arg,
                fp16=self.fp16,
                token=os.environ.get("HF_TOKEN"),
            )
            self.variant = variant
            dummy = np.zeros((2, CHUNK_LEN), dtype=np.float32)
            self._run_single_chunk_locked(dummy, seed=self.seed)
        with self.cache_lock:
            self.chunk_cache.clear()

    def get_source(self, path: str, stream_idx: int = 0) -> AudioSource:
        key = (path, stream_idx)
        with self.sources_lock:
            if key in self.sources:
                self.sources.move_to_end(key)
                return self.sources[key]
            src = AudioSource(path, stream_idx=stream_idx)
            self.sources[key] = src
            while len(self.sources) > 6:
                _, old = self.sources.popitem(last=False)
                old.close()
            return src

    def _run_single_chunk_locked(self, seg: np.ndarray, seed: int) -> np.ndarray:
        use_amp = self.fb.device.type in ("cuda", "mps") and self.fb.dtype != torch.float32
        x = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0).to(self.fb.device)
        with torch.inference_mode():
            with torch.amp.autocast(self.fb.device.type, dtype=self.fb.dtype, enabled=use_amp):
                y = self.fb.model.enhance_wav(x, steps=self.steps, solver="euler", seed=seed)
        return y[0].float().cpu().numpy()

    def _run_single_chunk(self, seg: np.ndarray, seed: int) -> np.ndarray:
        with self.infer_lock:
            return self._run_single_chunk_locked(seg, seed=seed)

    def get_enhanced_window(self, src: AudioSource, k: int) -> np.ndarray:
        """Compute or fetch cached enhanced window k covering [k*STEP_LEN, k*STEP_LEN + CHUNK_LEN)."""
        key = (src.path, src.stream_idx, self.variant, self.steps, k)
        with self.cache_lock:
            cached = self.chunk_cache.get(key)
            if cached is not None:
                self.chunk_cache.move_to_end(key)
                return cached

        start = k * STEP_LEN
        raw = src.read_window(start, CHUNK_LEN)
        # Reflect-pad tail if window extends past EOF
        valid = max(0, min(CHUNK_LEN, src.total_samples - start))
        if 0 < valid < CHUNK_LEN:
            tail = raw[:, :valid]
            pad_len = CHUNK_LEN - valid
            mode = "reflect" if valid > 1 else "edge"
            raw = np.pad(tail, ((0, 0), (0, pad_len)), mode=mode)

        enh = self._run_single_chunk(raw, seed=self.seed + k)
        with self.cache_lock:
            self.chunk_cache[key] = enh
            self.chunk_cache.move_to_end(key)
            while len(self.chunk_cache) > self.cache_chunks:
                self.chunk_cache.popitem(last=False)
        return enh

    def get_block_pcm16(self, src: AudioSource, k: int, prefetch: bool = True) -> bytes:
        """Return exact C1-continuous int16 PCM bytes for output block k: [k*STEP_LEN, (k+1)*STEP_LEN)."""
        w_cur = self.get_enhanced_window(src, k)
        if k == 0:
            block = w_cur[:, :STEP_LEN]
        else:
            w_prev = self.get_enhanced_window(src, k - 1)
            blended = w_prev[:, STEP_LEN : STEP_LEN + FADE_LEN] * (1.0 - RAMP[None, :]) + w_cur[:, :FADE_LEN] * RAMP[None, :]
            block = np.concatenate([blended, w_cur[:, FADE_LEN:STEP_LEN]], axis=-1)

        # Clip to total_samples for final block
        start = k * STEP_LEN
        rem = max(0, min(STEP_LEN, src.total_samples - start))
        block = block[:, :rem]

        if prefetch and (k + 1) * STEP_LEN < src.total_samples:
            self._schedule_prefetch(src, k + 1)

        pcm = np.round(np.clip(block.T, -1.0, 1.0) * 32767.0).astype("<i2")
        return pcm.tobytes()

    def _schedule_prefetch(self, src: AudioSource, k: int) -> None:
        key = (src.path, src.stream_idx, self.variant, self.steps, k)
        with self.cache_lock:
            if key in self.chunk_cache:
                return
        self.prefetch_pool.submit(self._safe_prefetch, src, k)

    def _safe_prefetch(self, src: AudioSource, k: int) -> None:
        try:
            self.get_enhanced_window(src, k)
        except Exception:
            pass


def make_handler(engine: OvertoneStreamEngine, token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            pass  # Keep mpv console clean

        def _check_token(self, qs: dict[str, list[str]]) -> bool:
            got = (qs.get("token") or [""])[0]
            return secrets.compare_digest(got, token)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _handle_audio(self, head_only: bool) -> None:
            engine.touch()
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if not self._check_token(qs):
                self._send_json(403, {"error": "forbidden"})
                return

            file_path = (qs.get("path") or [""])[0]
            if not file_path:
                self._send_json(400, {"error": "missing path"})
                return

            stream_idx = int((qs.get("stream") or ["0"])[0])
            req_model = (qs.get("model") or [""])[0]
            if req_model in ("base", "small") and req_model != engine.variant:
                engine.switch_variant(req_model)

            try:
                src = engine.get_source(file_path, stream_idx=stream_idx)
            except Exception as exc:
                self._send_json(404, {"error": str(exc)})
                return

            total_bytes = WAV_HEADER_SIZE + src.total_samples * BYTES_PER_FRAME
            range_hdr = self.headers.get("Range")
            start_byte = 0
            end_byte = total_bytes - 1
            status = 200

            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                lo_s, _, hi_s = spec.partition("-")
                if lo_s:
                    start_byte = int(lo_s)
                    if hi_s:
                        end_byte = min(total_bytes - 1, int(hi_s))
                elif hi_s:
                    suffix = int(hi_s)
                    start_byte = max(0, total_bytes - suffix)
                if start_byte >= total_bytes or start_byte > end_byte:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_bytes}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206

            content_len = end_byte - start_byte + 1
            self.send_response(status)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(content_len))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start_byte}-{end_byte}/{total_bytes}")
            self.send_header("Connection", "close")
            self.end_headers()

            if head_only:
                return

            pos = start_byte
            try:
                # 1. Emit & flush WAV header immediately so mpv/ffmpeg can seek without waiting for block 0
                if pos < WAV_HEADER_SIZE:
                    hdr = build_wav_header(src.total_samples)
                    hdr_end = min(WAV_HEADER_SIZE, end_byte + 1)
                    self.wfile.write(hdr[pos:hdr_end])
                    self.wfile.flush()
                    pos = hdr_end

                # 2. Stream enhanced PCM blocks covering [pos, end_byte]
                while pos <= end_byte:
                    engine.touch()
                    pcm_byte_pos = pos - WAV_HEADER_SIZE
                    sample_pos = pcm_byte_pos // BYTES_PER_FRAME
                    k = sample_pos // STEP_LEN
                    block_start_byte = WAV_HEADER_SIZE + k * STEP_LEN * BYTES_PER_FRAME
                    block_bytes = engine.get_block_pcm16(src, k, prefetch=False)
                    if not block_bytes:
                        break

                    slice_lo = pos - block_start_byte
                    slice_hi = min(len(block_bytes), (end_byte - block_start_byte) + 1)
                    if slice_hi <= slice_lo:
                        break
                    self.wfile.write(block_bytes[slice_lo:slice_hi])
                    self.wfile.flush()
                    pos += slice_hi - slice_lo
                    if (k + 1) * STEP_LEN < src.total_samples:
                        engine._schedule_prefetch(src, k + 1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Normal when mpv seeks or closes stream
                pass

        def do_HEAD(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/audio":
                self._handle_audio(head_only=True)
            else:
                self._send_json(404, {"error": "not found"})

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/health":
                engine.touch()
                if not self._check_token(qs):
                    self._send_json(403, {"error": "forbidden"})
                    return
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.variant,
                        "device": engine.fb.device.type,
                        "steps": engine.steps,
                    },
                )
            elif parsed.path == "/audio":
                self._handle_audio(head_only=False)
            elif parsed.path == "/switch":
                engine.touch()
                if not self._check_token(qs):
                    self._send_json(403, {"error": "forbidden"})
                    return
                variant = (qs.get("model") or [""])[0]
                if variant not in ("base", "small"):
                    self._send_json(400, {"error": "model must be base or small"})
                    return
                engine.switch_variant(variant)
                self._send_json(200, {"status": "ok", "model": engine.variant})
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def run_server(
    host: str = "127.0.0.1",
    port: int = 0,
    model: str = "small",
    repo: str = DEFAULT_REPO,
    device: str = "auto",
    fp16: bool = True,
    steps: int = 2,
    idle_timeout: int = 1800,
    state_file: Path | None = None,
    token: str | None = None,
) -> None:
    tok = token or secrets.token_urlsafe(24)
    engine = OvertoneStreamEngine(
        repo_id=repo,
        variant=model,
        device=device,
        fp16=fp16,
        steps=steps,
    )
    server = ThreadingHTTPServer((host, port), make_handler(engine, tok))
    actual_port = server.server_address[1]

    sf_path = state_file or default_state_file()
    sf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sf_path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(
            {
                "host": host,
                "port": actual_port,
                "token": tok,
                "pid": os.getpid(),
                "model": engine.variant,
                "device": engine.fb.device.type,
            }
        ),
        encoding="utf-8",
    )
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, sf_path)

    print(
        f"Overtone mpv server listening on http://{host}:{actual_port} "
        f"(model={engine.variant}, device={engine.fb.device.type}, steps={steps})",
        flush=True,
    )

    if idle_timeout > 0:
        def _watchdog() -> None:
            while True:
                time.sleep(15)
                if time.monotonic() - engine.last_activity > idle_timeout:
                    server.shutdown()
                    break

        threading.Thread(target=_watchdog, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        try:
            if sf_path.exists():
                data = json.loads(sf_path.read_text(encoding="utf-8"))
                if data.get("pid") == os.getpid():
                    sf_path.unlink(missing_ok=True)
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Overtone streaming server for mpv.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = ephemeral free port)")
    parser.add_argument("--model", choices=["base", "small"], default="small")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true", help="Disable float16/bfloat16 autocast")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--idle-timeout", type=int, default=1800, help="Auto-exit after N idle seconds (0=never)")
    parser.add_argument("--state-file", type=Path, default=None)
    parser.add_argument("--token", type=str, default=None)
    args = parser.parse_args()

    run_server(
        host=args.host,
        port=args.port,
        model=args.model,
        repo=args.repo,
        device=args.device,
        fp16=not args.no_fp16,
        steps=args.steps,
        idle_timeout=args.idle_timeout,
        state_file=args.state_file,
        token=args.token,
    )


if __name__ == "__main__":
    main()
