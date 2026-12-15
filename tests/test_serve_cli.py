"""Tests for the `serve` CLI wiring. They run without the optional server extras."""

import contextlib
import io
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from overtone.cli import main

FAKE_API = "overtone.api"


class _MissingModule(types.ModuleType):
    def __init__(self, missing):
        super().__init__(FAKE_API)
        self.missing = missing

    def __getattr__(self, name):
        raise ModuleNotFoundError(f"No module named '{self.missing}'", name=self.missing)


def _api(run_server=None):
    module = types.ModuleType(FAKE_API)
    module.run_server = run_server or MagicMock()
    return module


def _invoke(argv, api=None, env=None):
    """Run main() with a faked overtone.api; return (stdout, stderr, raised exception)."""
    out, err = io.StringIO(), io.StringIO()
    with (
        patch.dict(sys.modules, {FAKE_API: api} if api else {}),
        patch.dict(os.environ, env or {}),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        try:
            main(argv)
            exc = None
        except (SystemExit, ModuleNotFoundError) as caught:
            exc = caught
    return out.getvalue(), err.getvalue(), exc


class ServeHelpTests(unittest.TestCase):
    def test_enhance_help_stays_complete_and_lists_commands(self):
        out, _, exc = _invoke(["--help"])
        self.assertEqual(0, exc.code)
        for token in ("--steps", "--solver", "--subtype", "COMMAND --help", "serve", "mpv-server", "install-mpv"):
            self.assertIn(token, out)

    def test_serve_help_works_without_importing_api(self):
        out, _, exc = _invoke(["serve", "--help"], api=_MissingModule("fastapi"))
        self.assertEqual(0, exc.code)
        for token in ("--host", "--port", "--model", "--repo", "--device", "--no-fp16", "--api-key",
                      "--max-upload-mb", "127.0.0.1", "8000", "256", "small", "OVERTONE_API_KEY"):
            self.assertIn(token, out)


class ServeForwardingTests(unittest.TestCase):
    def test_defaults_are_forwarded(self):
        api = _api()
        _invoke(["serve"], api=api, env={"OVERTONE_API_KEY": ""})
        self.assertEqual(
            {"host": "127.0.0.1", "port": 8000, "model": "small", "repo": "mrfakename/overtone",
             "device": "auto", "fp16": True, "api_key": None, "max_upload_mb": 256},
            api.run_server.call_args.kwargs,
        )
        _invoke(["serve"], api=api, env={"OVERTONE_API_KEY": "env-key"})
        self.assertEqual("env-key", api.run_server.call_args.kwargs["api_key"])
        _invoke(["serve", "--api-key", "override"], api=api, env={"OVERTONE_API_KEY": "env-key"})
        self.assertEqual("override", api.run_server.call_args.kwargs["api_key"])

    def test_explicit_flags_are_forwarded(self):
        api = _api()
        _invoke(["serve", "--host", "0.0.0.0", "--port", "9001", "--model", "base", "--repo", "w",
                 "--device", "cpu", "--no-fp16", "--max-upload-mb", "512"],
                api=api, env={"OVERTONE_API_KEY": "env-key"})
        self.assertEqual(
            {"host": "0.0.0.0", "port": 9001, "model": "base", "repo": "w",
             "device": "cpu", "fp16": False, "api_key": "env-key", "max_upload_mb": 512},
            api.run_server.call_args.kwargs,
        )


class ServeErrorTests(unittest.TestCase):
    def test_invalid_arguments_are_rejected(self):
        cases = (["--max-upload-mb", "0"], ["--max-upload-mb", "abc"], ["--model", "large"], ["--device", "tpu"])
        for extra in cases:
            _, err, exc = _invoke(["serve", *extra])
            self.assertEqual(2, exc.code, extra)
            if extra == ["--max-upload-mb", "0"]:
                self.assertIn("positive integer", err)

    def test_server_dependency_missing_prints_install_hint(self):
        _, err, exc = _invoke(["serve"], api=_MissingModule("fastapi"))
        self.assertEqual(2, exc.code)
        self.assertIn('pip install "overtone-mlx[server]"', err)

    def test_unrelated_import_errors_propagate(self):
        _, _, exc = _invoke(["serve"], api=_MissingModule("mlx"))
        self.assertIsInstance(exc, ModuleNotFoundError)
        self.assertEqual("mlx", exc.name)

    def test_run_server_errors_are_not_swallowed(self):
        api = _api()
        api.run_server.side_effect = ModuleNotFoundError("boom", name="fastapi")
        _, _, exc = _invoke(["serve"], api=api)
        self.assertIsInstance(exc, ModuleNotFoundError)
        self.assertEqual("boom", str(exc))


if __name__ == "__main__":
    unittest.main()
