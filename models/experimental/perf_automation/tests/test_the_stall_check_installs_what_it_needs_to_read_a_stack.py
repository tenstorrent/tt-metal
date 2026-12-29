# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The stall check installs py-spy when it is missing, instead of silently losing its stack check.

GLM-5.3-Flash on a 32-chip BH Galaxy, 2026-12-11. Progress excludes CPU, so the stack is the only
signal that tells pure in-process work from a livelock -- and py-spy was in no requirements file.
Three profiles in a row captured in ~16 min each and were then killed ~11 min into tracy's ops-report
build: no log line (the tool runs children at WARNING), no syscall, no byte, and no stack to read.
"""

import subprocess
import sys
from pathlib import Path

_PA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PA))

import agent.pkgtools as K  # noqa: E402
import agent.probes as P  # noqa: E402


def _box(monkeypatch, tmp_path, install_works=True):
    """A venv in tmp_path without py-spy; a pip that drops one beside the interpreter (or fails)."""
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.delenv(K.NO_SYSTEM_INSTALL_ENV, raising=False)
    monkeypatch.setattr(K, "_SYSTEM_TOOL_TRIED", {})
    monkeypatch.setattr(P, "_PY_SPY_MISSING_TOLD", [False])
    calls = []

    def _pip(args, timeout_s=600, check=False):
        calls.append(list(args))
        if install_works:
            exe = tmp_path / "py-spy"
            exe.write_text("#!/bin/sh\n")
            exe.chmod(0o755)
        return subprocess.CompletedProcess(args, 0 if install_works else 1, "", "")

    monkeypatch.setattr(K, "run_pip", _pip)
    return calls


def test_a_missing_py_spy_is_installed_into_the_interpreters_env(monkeypatch, tmp_path):
    calls = _box(monkeypatch, tmp_path)
    assert P._py_spy_exe() == str(tmp_path / "py-spy")
    assert len(calls) == 1 and calls[0][:2] == ["install", "py-spy"]


def test_a_present_py_spy_is_not_reinstalled(monkeypatch, tmp_path):
    calls = _box(monkeypatch, tmp_path)
    P._py_spy_exe()
    P._py_spy_exe()
    assert len(calls) == 1


def test_an_install_that_fails_is_tried_once_and_said_once(monkeypatch, tmp_path, capsys):
    calls = _box(monkeypatch, tmp_path, install_works=False)
    assert P._py_spy_exe() == ""
    assert P._py_spy_exe() == ""
    assert len(calls) == 1, "a box where the install cannot work was asked again on every poll"
    assert capsys.readouterr().err.count("py-spy is not installed") == 1
    assert P._stack_fingerprint(1) == ""


def test_the_opt_out_is_honoured(monkeypatch, tmp_path, capsys):
    calls = _box(monkeypatch, tmp_path)
    monkeypatch.setenv(K.NO_SYSTEM_INSTALL_ENV, "1")
    assert P._py_spy_exe() == ""
    assert calls == []
    assert K.NO_SYSTEM_INSTALL_ENV in capsys.readouterr().err


def test_a_pip_that_raises_is_reported_as_absent_not_raised(monkeypatch, tmp_path):
    _box(monkeypatch, tmp_path)

    def _boom(*_a, **_k):
        raise OSError("no uv")

    monkeypatch.setattr(K, "run_pip", _boom)
    assert P._py_spy_exe() == ""
