"""Command-line interface for Overtone."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from .inference import DEFAULT_REPO, Overtone, load_audio, save_audio
from .spectral import SAMPLE_RATE


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="overtone",
        description="Restore compressed or band-limited stereo audio to 48 kHz.",
    )
    parser.add_argument("input", type=Path, help="Input audio file (mp3, aac, m4a, ogg, opus, wav, flac)")
    parser.add_argument("output", type=Path, help="Output audio file (.flac or .wav)")
    parser.add_argument(
        "--model",
        choices=["base", "small"],
        default="base",
        help="Model variant: base (30.8M, default) or small (18.7M, faster)",
    )
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO, help="Hugging Face model repo ID")
    parser.add_argument("--weights", type=Path, default=None, help="Local .safetensors weights path")
    parser.add_argument("--config", type=Path, default=None, help="Local .json config path (required with --weights)")
    parser.add_argument("--steps", type=int, default=2, help="ODE integration steps (default: 2)")
    parser.add_argument("--solver", choices=["euler", "midpoint"], default="euler")
    parser.add_argument("--device", type=str, default="auto", help="cuda, mps, cpu, or auto")
    parser.add_argument("--fp16", action="store_true", help="Use float16 on MPS or bfloat16 on CUDA")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subtype", type=str, default="PCM_24", help="Output PCM subtype (default: PCM_24)")
    args = parser.parse_args()

    if args.weights is not None:
        config_path = args.config or args.weights.with_suffix(".json")
        fb = Overtone.from_local(args.weights, config_path, device=args.device, fp16=args.fp16)
    else:
        fb = Overtone.from_pretrained(
            repo_id=args.repo,
            variant=args.model,
            device=args.device,
            fp16=args.fp16,
            token=os.environ.get("HF_TOKEN"),
        )

    wav = load_audio(args.input)
    dur_s = wav.shape[1] / SAMPLE_RATE

    t0 = time.perf_counter()
    enh = fb.enhance(wav, steps=args.steps, solver=args.solver, seed=args.seed)
    if fb.device.type == "cuda":
        torch.cuda.synchronize()
    elif fb.device.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0

    save_audio(args.output, enh, subtype=args.subtype)
    rtf = dt / max(dur_s, 1e-6)
    print(
        f"{args.input.name} -> {args.output} "
        f"({dur_s:.2f}s in {dt:.2f}s, {1.0 / max(rtf, 1e-6):.1f}x realtime on {fb.device.type})"
    )


if __name__ == "__main__":
    main()
