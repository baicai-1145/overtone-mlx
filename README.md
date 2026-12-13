# Overtone

48 kHz stereo audio bandwidth extension and codec restoration.

**Links:** [Weights (Hugging Face)](https://huggingface.co/mrfakename/overtone) | [Demo Space](https://huggingface.co/spaces/mrfakename/overtone-demo)

> **Note:** This is an experimental release and outputs can still contain audible artifacts. A more thoroughly trained release will follow later.

Overtone restores compressed or band-limited stereo audio (low-bitrate MP3, AAC, Ogg Vorbis, Opus, lowpass-filtered tracks) back to full 48 kHz bandwidth in 2 flow-matching steps. It operates directly in cubic-compressed Mid/Side complex STFT space with a 2D Conv U-Net and Axial DiT bottleneck, without a separate neural vocoder.

This repository contains inference code only.

![Input vs Restored Spectrograms](assets/spectrograms.png)

## Models

| Variant | Parameters | Size (FP16) | Default steps | MPS FP16 speed | Notes |
|---|---:|---:|---:|---:|---|
| `base` | 30.8M | 61.6 MB | 2 | ~1.4x realtime | Dual-scale 0–9 / 9–24 kHz bottleneck, gated residual (default) |
| `small` | 18.7M | 37.4 MB | 2 | ~4.2x realtime | Uniform 32-band bottleneck, faster inference |

Weights are stored as `.safetensors` in [mrfakename/overtone](https://huggingface.co/mrfakename/overtone).

## Install

```bash
pip install git+https://github.com/fakerybakery/overtone.git
```

Or from a local checkout:

```bash
pip install -e .
```

## CLI

```bash
# Default (base model, 2 Euler steps, auto device)
overtone input.mp3 output.flac

# Faster small model with FP16/BF16 autocast
overtone input.mp3 output.flac --model small --fp16

# Use local safetensors weights
overtone input.mp3 output.flac --weights overtone-base.safetensors --config overtone-base.json --fp16
```

## Python API

```python
from overtone import Overtone

model = Overtone.from_pretrained("mrfakename/overtone", variant="base", fp16=True)
model.enhance_file("input.mp3", "output.flac", steps=2)
```

For in-memory stereo waveforms (`float32` numpy array of shape `[2, N]` at 48 kHz):

```python
from overtone import Overtone, load_audio, save_audio

model = Overtone.from_pretrained("mrfakename/overtone", variant="base", fp16=True)
wav = load_audio("input.mp3")
restored = model.enhance(wav, steps=2, seed=42)
save_audio("output.flac", restored)
```

## mpv Plugin

Stream restored 48 kHz audio live inside `mpv` for local music or video files (`.mp3`, `.m4a`, `.ogg`, `.opus`, `.mkv`, `.mp4`, etc.) with seeking and instant A/B toggling:

```bash
pip install git+https://github.com/fakerybakery/overtone.git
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

Short 8-second excerpts comparing degraded inputs against `base` (2 steps, 48 kHz FLAC) are included in `samples/`:

| Clip | Input | Restored (48 kHz) |
|---|---|---|
| Daft Punk — Get Lucky (32 kbps MP3, 22 kHz) | [input](samples/get_lucky_input.mp3) | [restored](samples/get_lucky_restored.flac) |
| Radiohead — Jigsaw Falling Into Place (32 kbps MP3, 22 kHz) | [input](samples/jigsaw_input.mp3) | [restored](samples/jigsaw_restored.flac) |
| Fleetwood Mac — Dreams (32 kbps MP3, 22 kHz) | [input](samples/dreams_input.mp3) | [restored](samples/dreams_restored.flac) |
| Dave Brubeck — Take Five (32 kbps MP3, 22 kHz) | [input](samples/take_five_input.mp3) | [restored](samples/take_five_restored.flac) |
| Dua Lipa — Levitating (48 kbps AAC, 24 kHz) | [input](samples/levitating_input.m4a) | [restored](samples/levitating_restored.flac) |

## License

Apache 2.0
