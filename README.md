# Overtone MLX

Restore compressed or band-limited stereo audio to 48 kHz on Apple silicon. This fork ports [Overtone by fakerybakery](https://github.com/fakerybakery/overtone) to MLX, with GPU kernels for the convolution and attention layers. Inference runs without PyTorch or MPS.

MLX loads the [original checkpoints](https://huggingface.co/mrfakename/overtone) directly. The network runs in FP16 by default. Spectral transforms, waveform normalization and the two-step flow solver use float32.

The model is experimental and can introduce audible artifacts. Listen to the [upstream samples](#samples) or try the [original demo](https://huggingface.co/spaces/mrfakename/overtone-demo).

![Input vs Restored Spectrograms](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/assets/spectrograms.png)

## Models

| Variant | Parameters | Size (FP16) | Default steps | Notes |
|---|---:|---:|---:|---|
| `base` | 30.8M | 61.6 MB | 2 | Dual-scale 0–9 / 9–24 kHz bottleneck, gated residual (default) |
| `small` | 18.7M | 37.4 MB | 2 | Uniform 32-band bottleneck, faster inference |

Weights are stored as `.safetensors` in [mrfakename/overtone](https://huggingface.co/mrfakename/overtone).

## Quick start

Use Python 3.10 or later on an Apple silicon Mac. Create a fresh environment because this fork and the original project share the `overtone` command and import name.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install overtone-mlx
overtone-mlx input.mp3 restored.flac --fast
```

Replace `input.mp3` with your audio file. Both `overtone-mlx` and `overtone` run the same CLI. In Python, use `from overtone import Overtone`.

The first run downloads the Small model and its configuration from Hugging Face. For offline use, place both `overtone-small.safetensors` and `overtone-small.json` in `weights/` and pass `--repo weights`.

## CLI

```bash
# Default base model, 2 Euler steps, MLX GPU
overtone input.mp3 output.flac

# Full two-step Small restoration with local weights
overtone input.mp3 output.flac --repo weights --fast

# Select an individual checkpoint and its adjacent JSON file
overtone input.mp3 output.flac --weights weights/overtone-base.safetensors
```

The CLI decodes, enhances and writes overlapping windows incrementally. Memory use stays bounded for long recordings.

`--fast` selects `small` and keeps the standard two Euler steps, 2.72 s windows and 25% overlap. An explicit `--model` or `--weights` takes precedence. The one-step setting can severely attenuate restored high frequencies.

## Performance on M4

Measured on a MacBook Air with an 8-core M4 GPU, 16 GB of unified memory and MLX 0.32.5.

| Model | Audio processed | Elapsed time | Realtime speed | Peak process memory |
|---|---:|---:|---:|---:|
| Small | 80 s | 11.63 s | 6.88× | 745 MiB |
| Base | 80 s | 37.54 s | 2.13× | 770 MiB |

Each model processed the five bundled 8-second inputs twice with two Euler steps, 2.72 s windows and 25% overlap. Timing starts after model loading and includes decoding, inference, overlap-add and FLAC writing. Speed varies with GPU load and sustained use.

Both variants use fused MLX Metal kernels. Eligible 3×3 convolutions keep eight Winograd tiles in threadgroup memory through activation, convolution and residual addition. The attention kernel projects Q, K and V directly into the attention layout, including normalization and rotary embeddings. The feed-forward kernel combines the two input projections with SwiGLU. Small also computes adjacent output frames together. These optimizations can introduce small floating-point differences. Use `--no-fp16` for the float32 network with standard MLX operations.

Streaming inference queues one window ahead so the GPU can run during audio I/O. For standard windows, MLX uses a 512 MiB working memory budget and a 384 MiB cache budget. Windows shorter than 64 STFT hops use 256 MiB and 192 MiB respectively. These are soft limits. Peak process memory can be higher. The inference code respects lower limits set by the caller and restores the previous settings after submitting each window.

## Python API

```python
from overtone import Overtone

model = Overtone.from_pretrained(variant="small")
frames = model.enhance_file("input.mp3", "output.flac", steps=2, return_audio=False)
```

`return_audio=False` streams the file and returns the sample count per channel. The default returns the full restored array. A fixed seed is reproducible in MLX, whose noise generator differs from the original implementation.

For in-memory stereo waveforms, use a `float32` NumPy array of shape `[2, N]` at 48 kHz.

```python
from overtone import Overtone, load_audio, save_audio

model = Overtone.from_pretrained("mrfakename/overtone", variant="base", fp16=True)
wav = load_audio("input.mp3")
restored = model.enhance(wav, steps=2, seed=42)
save_audio("output.flac", restored)
```

## HTTP API

Install the optional server dependencies from PyPI. The regular CLI and Python API work without them.

```bash
python -m pip install --upgrade 'overtone-mlx[server]'
overtone-mlx serve --model small --port 8000
```

The server loads one model at startup and runs requests in order on one MLX worker. It defaults to Small with two Euler steps. Use `--model base` for Base or `--repo weights` for local checkpoints. Open [Swagger UI](http://127.0.0.1:8000/docs) to try the endpoints.

Upload an audio file as the multipart field `file`. The output is 48 kHz stereo WAV with 24-bit PCM.

```bash
api=http://127.0.0.1:8000
curl -fS -F 'file=@input.mp3' "$api/v1/enhance" -o restored.wav
curl -fS -N -F 'file=@input.mp3' "$api/v1/enhance/stream" | ffplay -nodisp -autoexit -i -
```

The streaming endpoint starts sending PCM after the first enhanced block. The WAV header uses unknown sizes (`0xffffffff`). Use `/v1/enhance` for a file with the final frame count.

For asynchronous processing, submit the file and poll the job ID from the JSON response.

```bash
curl -fS -F 'file=@input.mp3' "$api/v1/jobs"
# Set id to the returned id, then poll until status is completed.
curl -fS "$api/v1/jobs/$id"
curl -fS "$api/v1/jobs/$id/result" -o restored.wav
```

Job status is `queued`, `running`, `completed` or `failed`. Progress ranges from 0 to 1 and can be null when the duration is unknown. A completed job includes a `result_url`. Downloading early returns 409. The server keeps the last eight finished jobs for up to one hour. Expired and unknown IDs return 404. Stopping the server clears the files.

Uploads are limited to 256 MiB by default (`--max-upload-mb`) and one hour of audio. The shared queue accepts eight outstanding requests including uploads. A full queue returns 429 with a `Retry-After` header.

The default listener is `127.0.0.1`. Set `OVERTONE_API_KEY` before startup to protect all `/v1` routes, including `GET /v1/models`. A key is required when binding beyond loopback. Send it in the Authorization header.

```bash
curl -fS -H "Authorization: Bearer $OVERTONE_API_KEY" "$api/v1/models"
```

`GET /health`, `/docs` and `/openapi.json` remain public. The server uses plain HTTP, so use a trusted network or a TLS reverse proxy for remote access.

## mpv Plugin

Stream restored 48 kHz audio live inside `mpv` for local music or video files (`.mp3`, `.m4a`, `.ogg`, `.opus`, `.mkv`, `.mp4`, etc.) with seeking and instant A/B toggling:

```bash
overtone install-mpv
```

Controls in `mpv`:
- **`Alt+o`** — toggle Overtone ON / OFF (first press starts a local loopback server and adds the restored audio track; subsequent presses switch instantly between original and restored audio)
- **`Alt+O`** (`Alt+Shift+o`) — switch between `small` (default, faster for real-time playback) and `base`

Options live in `~/.config/mpv/script-opts/overtone.conf` (e.g. set `auto_enable=yes` or `model=base`). To remove:

```bash
overtone uninstall-mpv
```

How it works: `overtone.lua` launches a local loopback (`127.0.0.1`, token-authenticated) HTTP server (`overtone mpv-server`) that serves the active audio stream as an HTTP `Range`-seekable 48 kHz WAV processed in overlap-add chunks with lookahead prefetching, attached via `mpv`'s `audio-add` so A/V sync and timeline seeking stay intact.

## Samples

The [source repository](https://github.com/baicai-1145/overtone-mlx) includes 8-second excerpts comparing degraded inputs with the original Base model's two-step output.

| Clip | Input | Restored (48 kHz) |
|---|---|---|
| Daft Punk — Get Lucky (32 kbps MP3, 22 kHz) | [input](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/get_lucky_input.mp3) | [restored](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/get_lucky_restored.flac) |
| Radiohead — Jigsaw Falling Into Place (32 kbps MP3, 22 kHz) | [input](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/jigsaw_input.mp3) | [restored](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/jigsaw_restored.flac) |
| Fleetwood Mac — Dreams (32 kbps MP3, 22 kHz) | [input](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/dreams_input.mp3) | [restored](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/dreams_restored.flac) |
| Dave Brubeck — Take Five (32 kbps MP3, 22 kHz) | [input](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/take_five_input.mp3) | [restored](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/take_five_restored.flac) |
| Dua Lipa — Levitating (48 kbps AAC, 24 kHz) | [input](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/levitating_input.m4a) | [restored](https://raw.githubusercontent.com/baicai-1145/overtone-mlx/main/samples/levitating_restored.flac) |

## Tests

For development, install from a checkout in a fresh virtual environment.

```bash
git clone https://github.com/baicai-1145/overtone-mlx.git
cd overtone-mlx
python -m pip install -e '.[server]' httpx
python -m unittest discover -s tests -v
```

The checkpoint tests use local files in `weights/` and skip when the Small checkpoint is absent. HTTP integration tests skip when the server extra or HTTP client is missing.

## License and credits

This fork retains the [Apache 2.0 license](https://github.com/baicai-1145/overtone-mlx/blob/main/LICENSE) and the original project's samples and spectrogram. The MLX port changes model inference, audio processing, the CLI and the mpv backend. Model weights are distributed separately by [mrfakename](https://huggingface.co/mrfakename/overtone).
