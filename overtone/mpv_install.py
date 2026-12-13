"""Install / uninstall the Overtone mpv Lua plugin."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .mpv_server import default_state_file


def default_mpv_config_dir() -> Path:
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "mpv"
        return Path.home() / "AppData" / "Roaming" / "mpv"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "mpv"
    return Path.home() / ".config" / "mpv"


def plugin_lua_source() -> Path:
    return Path(__file__).resolve().parent / "mpv_plugin" / "overtone.lua"


def install_mpv_plugin(
    mpv_dir: Path | None = None,
    model: str = "small",
    auto_enable: bool = False,
    fp16: bool = True,
    steps: int = 2,
    device: str = "auto",
) -> tuple[Path, Path]:
    cfg_dir = (mpv_dir or default_mpv_config_dir()).expanduser().resolve()
    scripts_dir = cfg_dir / "scripts"
    opts_dir = cfg_dir / "script-opts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    opts_dir.mkdir(parents=True, exist_ok=True)

    dst_lua = scripts_dir / "overtone.lua"
    shutil.copy2(plugin_lua_source(), dst_lua)

    dst_conf = opts_dir / "overtone.conf"
    conf_lines = [
        f"python_bin={sys.executable}",
        f"model={model}",
        f"fp16={'yes' if fp16 else 'no'}",
        f"steps={steps}",
        f"device={device}",
        f"auto_enable={'yes' if auto_enable else 'no'}",
        f"state_file={default_state_file()}",
        "",
    ]
    dst_conf.write_text("\n".join(conf_lines), encoding="utf-8")
    return dst_lua, dst_conf


def uninstall_mpv_plugin(mpv_dir: Path | None = None) -> list[Path]:
    cfg_dir = (mpv_dir or default_mpv_config_dir()).expanduser().resolve()
    removed: list[Path] = []
    for rel in ("scripts/overtone.lua", "script-opts/overtone.conf"):
        p = cfg_dir / rel
        if p.exists():
            p.unlink()
            removed.append(p)
    return removed
