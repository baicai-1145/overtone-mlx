"""Overtone command-line interface adapted for MLX inference."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from .inference import DEFAULT_REPO, Overtone
from .mpv_install import install_mpv_plugin, uninstall_mpv_plugin
from .spectral import SAMPLE_RATE


def _run_enhance(argv: list[str]) -> None:
    prog = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(
        description="Restore compressed or band-limited stereo audio to 48 kHz.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "commands:\n"
            f"  {prog} serve [options]        HTTP API server (needs overtone-mlx[server])\n"
            f"  {prog} mpv-server [options]   local streaming server for mpv\n"
            f"  {prog} install-mpv [options]  install the mpv plugin\n"
            f"  {prog} uninstall-mpv          remove the mpv plugin\n"
            f"\nRun '{prog} COMMAND --help' for command options."
        ),
    )
    parser.add_argument("input", type=Path, help="Input audio file (mp3, aac, m4a, ogg, opus, wav, flac)")
    parser.add_argument("output", type=Path, help="Output audio file (.flac or .wav)")
    parser.add_argument(
        "--model",
        choices=["base", "small"],
        help="Choose base (30.8M, default) or small (18.7M, faster)",
    )
    parser.add_argument("--fast", action="store_true", help="Select small with the full two-step restoration")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Local weights directory or Hugging Face model repo ID")
    parser.add_argument("--weights", type=Path, default=None, help="Local .safetensors weights path")
    parser.add_argument("--config", type=Path, default=None, help="Defaults to the .json next to --weights")
    parser.add_argument("--steps", type=int, default=2, help="ODE integration steps (default 2)")
    parser.add_argument("--solver", choices=["euler", "midpoint"], default="euler")
    parser.add_argument("--device", choices=["auto", "mlx", "gpu", "cpu"], default="auto", help="MLX GPU by default")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="FP16 network (default)")
    parser.add_argument("--chunk-seconds", type=float, default=2.72, help="Window length in seconds (default 2.72)")
    parser.add_argument("--overlap", type=float, default=0.25, help="Fraction of overlap between windows (default 0.25)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subtype", type=str, default="PCM_24", help="Output PCM subtype (default: PCM_24)")
    args = parser.parse_args(argv)

    if args.weights is not None:
        config_path = args.config or args.weights.with_suffix(".json")
        fb = Overtone.from_local(args.weights, config_path, device=args.device, fp16=args.fp16)
    else:
        fb = Overtone.from_pretrained(
            repo_id=args.repo,
            variant=args.model or ("small" if args.fast else "base"),
            device=args.device,
            fp16=args.fp16,
            token=os.environ.get("HF_TOKEN"),
        )

    t0 = time.perf_counter()
    samples = fb.enhance_file(
        args.input,
        args.output,
        steps=args.steps,
        solver=args.solver,
        seed=args.seed,
        subtype=args.subtype,
        chunk_seconds=args.chunk_seconds,
        overlap=args.overlap,
        return_audio=False,
    )
    dt = time.perf_counter() - t0
    dur_s = samples / SAMPLE_RATE
    rtf = dt / max(dur_s, 1e-6)
    print(
        f"{args.input.name} -> {args.output} "
        f"({dur_s:.2f}s in {dt:.2f}s, {1.0 / max(rtf, 1e-6):.1f}x realtime on MLX {fb.device.type.name})"
    )


def _run_install_mpv(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} install-mpv",
        description="Install the Overtone mpv plugin (toggle with Alt+o).",
    )
    parser.add_argument("--dir", type=Path, default=None, help="Custom mpv config directory")
    parser.add_argument("--model", choices=["small", "base"], default="small", help="Default model (default: small)")
    parser.add_argument("--auto-enable", action="store_true", help="Automatically enable on every file opened in mpv")
    parser.add_argument("--no-fp16", action="store_true", help="Use float32 network weights")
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
        prog=f"{Path(sys.argv[0]).name} uninstall-mpv",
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
    from .mpv_server import run_server

    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} mpv-server",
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


def _run_serve(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} serve",
        description="Serve 48 kHz restoration over an HTTP API.",
        epilog='Requires pip install "overtone-mlx[server]". A non-loopback --host needs a non-empty --api-key.',
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--model", choices=["small", "base"], default="small", help="Default model (default: small)"
    )
    parser.add_argument(
        "--repo", default=DEFAULT_REPO, help="Local weights directory or Hugging Face model repo ID"
    )
    parser.add_argument(
        "--device", choices=["auto", "mlx", "gpu", "cpu"], default="auto", help="MLX device (default: auto)"
    )
    parser.add_argument("--no-fp16", action="store_true", help="Use float32 network weights")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OVERTONE_API_KEY") or None,
        help="API key, required for non-loopback hosts (default: $OVERTONE_API_KEY)",
    )
    parser.add_argument(
        "--max-upload-mb", type=int, default=256, help="Maximum upload size in MiB (default: 256)"
    )
    args = parser.parse_args(argv)
    if args.max_upload_mb <= 0:
        parser.error("--max-upload-mb must be a positive integer")

    try:
        from .api import run_server
    except ModuleNotFoundError as exc:
        server_modules = {"fastapi", "uvicorn", "starlette", "python_multipart", "multipart"}
        if (exc.name or "").split(".")[0] not in server_modules:
            raise
        parser.error(
            f'Missing {exc.name}. Run pip install "overtone-mlx[server]" '
            'or pip install ".[server]" from a checkout.'
        )
    run_server(
        host=args.host,
        port=args.port,
        model=args.model,
        repo=args.repo,
        device=args.device,
        fp16=not args.no_fp16,
        api_key=args.api_key,
        max_upload_mb=args.max_upload_mb,
    )


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "serve":
        _run_serve(args[1:])
    elif args and args[0] == "install-mpv":
        _run_install_mpv(args[1:])
    elif args and args[0] == "uninstall-mpv":
        _run_uninstall_mpv(args[1:])
    elif args and args[0] == "mpv-server":
        _run_mpv_server(args[1:])
    else:
        _run_enhance(args)


if __name__ == "__main__":
    main()
