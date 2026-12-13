"""Command-line interface for Overtone."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from .inference import DEFAULT_REPO, Overtone, load_audio, save_audio
from .mpv_install import install_mpv_plugin, uninstall_mpv_plugin
from .mpv_server import run_server
from .spectral import SAMPLE_RATE


def _run_enhance(argv: list[str]) -> None:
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
    args = parser.parse_args(argv)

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


def _run_install_mpv(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="overtone install-mpv",
        description="Install the Overtone mpv plugin (toggle with Alt+o).",
    )
    parser.add_argument("--dir", type=Path, default=None, help="Custom mpv config directory")
    parser.add_argument("--model", choices=["small", "base"], default="small", help="Default model (default: small)")
    parser.add_argument("--auto-enable", action="store_true", help="Automatically enable on every file opened in mpv")
    parser.add_argument("--no-fp16", action="store_true", help="Disable float16/bfloat16 autocast")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    lua_path, conf_path = install_mpv_plugin(
        mpv_dir=args.dir,
        model=args.model,
        auto_enable=args.auto_enable,
        fp16=not args.no_fp16,
        steps=args.steps,
        device=args.device,
    )
    print(f"Installed mpv script: {lua_path}")
    print(f"Wrote mpv config:     {conf_path}")
    print("Controls in mpv: Alt+o (toggle ON/OFF), Alt+O (switch small/base)")


def _run_uninstall_mpv(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="overtone uninstall-mpv",
        description="Remove the Overtone mpv plugin.",
    )
    parser.add_argument("--dir", type=Path, default=None, help="Custom mpv config directory")
    args = parser.parse_args(argv)

    removed = uninstall_mpv_plugin(mpv_dir=args.dir)
    if removed:
        for p in removed:
            print(f"Removed {p}")
    else:
        print("No Overtone mpv plugin files found.")


def _run_mpv_server(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="overtone mpv-server",
        description="Run the local HTTP streaming server for mpv.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--model", choices=["base", "small"], default="small")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--idle-timeout", type=int, default=1800)
    args = parser.parse_args(argv)

    run_server(
        host=args.host,
        port=args.port,
        model=args.model,
        repo=args.repo,
        device=args.device,
        fp16=not args.no_fp16,
        steps=args.steps,
        idle_timeout=args.idle_timeout,
    )


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "install-mpv":
        _run_install_mpv(args[1:])
    elif args and args[0] == "uninstall-mpv":
        _run_uninstall_mpv(args[1:])
    elif args and args[0] == "mpv-server":
        _run_mpv_server(args[1:])
    else:
        _run_enhance(args)


if __name__ == "__main__":
    main()
